"""Better Dupire Regime 1.0.0 • comparaison originale et benchmark complet CPU/CUDA."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import time


def plan(devices, repeat, first):
    order = ["cpu", "cuda"] if first == "cpu" else ["cuda", "cpu"]
    for i in range(1, repeat + 1):
        for d in (order if i % 2 else order[::-1]) if devices == "both" else [devices]:
            yield i, d


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def watch(out, follow):
    last = None
    while True:
        base = read(out / "status.json")
        detail = ""
        path = out / base.get("folder", ".")
        info = path / "progression.json"
        if info.is_file():
            h = read(info)
            phase = h["phase"]
            if phase != "complete":
                s = path / phase / "status.json"
                detail = f" | {h['step']}/4 {h['title']} | {max(0, time.time() - h['started_unix']):.0f} s"
                if s.is_file():
                    x = read(s)
                    detail += (
                        f" | {x.get('stage', x.get('step', '-'))} {x.get('title', '')}"
                    )
                    if "stage_pct" in x:
                        detail += f" {x['stage_pct']} %"
        line = (
            f"{base['state']} | {base.get('index', 0)}/{base.get('total', 0)} {base.get('folder', '')}"
            + detail
        )
        if base.get("error"):
            line += " | " + base["error"]
        if line != last:
            print(line, flush=True)
            last = line
        if not follow or base["state"] not in ["running", "checking"]:
            return
        time.sleep(3)


def bench(a):
    from pipeline import execute
    from report import (
        check,
        setup,
        write_json,
        inspect_trial,
        compare_files,
        seal,
        summary,
    )
    from better_dupire import Engine
    from better_dupire.market import verify_data
    from tqdm import tqdm

    out = a.out.resolve()
    plans = list(plan(a.devices, a.repeat, a.first))
    if (
        out.exists()
        and any(out.iterdir())
        and not (a.resume and (out / "session.json").is_file())
    ):
        raise ValueError(
            "Sortie non vide. Choisir un autre dossier ou --resume sur la meme session."
        )
    print("Verification des donnees et des moteurs hors chronometre", flush=True)
    verify_data()
    hw = {}
    for d in dict.fromkeys(x[1] for x in plans):
        try:
            e = Engine(d, a.gpu_id)
        except (RuntimeError, OSError) as err:
            raise SystemExit(
                f"Verification {d} impossible. Aucun repli automatique. {err}"
            ) from err
        check(bool(e.gpu) == (d == "cuda"), "Moteur inattendu")
        hw[d] = e.verify()["device"]
        print(d, hw[d], flush=True)
        if e.gpu:
            e.gpu.close()
        del e
    sig = setup(a, hw)
    out.mkdir(exist_ok=True, parents=True)
    config = out / "session.json"
    if config.exists():
        check(
            sig == read(config), "Parametres, environnement, materiel ou code modifies"
        )
        if (out / "status.json").is_file() and read(out / "status.json")[
            "state"
        ] == "complete":
            raise ValueError(
                "Session terminee. Voir resultat.json ou choisir un nouveau dossier."
            )
    else:
        write_json(config, sig)
    rows = []
    logs = []
    checks = []
    previous = {}
    folders = {}
    state = dict(state="checking", total=len(plans), index=0)

    def update(**kw):
        state.update(kw)
        write_json(out / "status.json", state)

    try:
        update()
        with tqdm(
            total=len(plans),
            desc="Passages complets",
            unit="passage",
            disable=a.quiet,
            dynamic_ncols=True,
            ascii=os.name == "nt",
        ) as bar:
            for j, (pair, dev) in enumerate(plans, 1):
                prefix = f"{pair:02d}" + dev[0] + ("u" if dev == "cuda" else "p")
                # One isolated directory per attempt. A partial run is never timed again from a cache.
                candidates = sorted(out.glob(prefix + "-*"))
                finished = [p for p in candidates if (p / "validated.json").is_file()]
                check(
                    len(finished) <= 1,
                    "Plusieurs mesures validees pour le meme passage",
                )
                folder = (
                    finished[0] if finished else out / f"{prefix}-{len(candidates) + 1}"
                )
                update(
                    state="running", index=j, folder=folder.name, device=dev, pair=pair
                )
                print(
                    f"\n[Passage {j}/{len(plans)}] paire {pair} | {dev} | {folder.name}",
                    flush=True,
                )
                if finished:
                    check(
                        a.resume and seal(folder) == read(folder / "validated.json"),
                        "Fichiers de reprise modifies",
                    )
                    print(
                        "Passage complet deja valide, verification hors chronometre",
                        flush=True,
                    )
                else:
                    execute(folder, dev, a.gpu_id, a.workers, a.quiet)
                update(state="checking")
                row, details = inspect_trial(folder, dev, a.workers, a.gpu_id)
                check(
                    row["device_name"] == hw[dev],
                    "Materiel different du controle initial",
                )
                desc = dict(pair=pair, order=j, folder=folder.name)
                rows.append({**desc, **row})
                logs.extend([{**desc, "device": dev, **x} for x in details])
                folders[pair, dev] = folder

                def compare(left, right, kind, pair=pair):
                    for record in compare_files(left, right):
                        checks.append(
                            dict(
                                pair=pair,
                                kind=kind,
                                left=left.name,
                                right=right.name,
                                **record,
                            )
                        )

                if dev in previous:
                    compare(previous[dev], folder, "repeat")
                previous.setdefault(dev, folder)
                if (pair, "cpu") in folders and (pair, "cuda") in folders:
                    compare(folders[pair, "cpu"], folders[pair, "cuda"], "cpu_cuda")
                if not finished:
                    write_json(folder / "validated.json", seal(folder))
                ok = summary(out, rows, logs, checks, finished=j == len(plans))
                bar.update(1)
                bar.set_postfix(last_s=round(row["wall_s"], 1))
                print(
                    f"Passage {j} | total {row['wall_s']:.2f} s | {row['native_calls']} appels {dev} | {row['monthly']} prix mensuels",
                    flush=True,
                )
        update(state="complete" if ok else "diff")
        print("Rapports", out, flush=True)
        return 0 if ok else 2
    except BaseException as exc:
        update(
            state="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            error=str(exc)[:900],
        )
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser(
        "bench", help="Calculs complets sans cache et controles par paire"
    )
    b.add_argument("--devices", choices=["both", "cpu", "cuda"], default="both")
    b.add_argument("--first", choices=["cpu", "cuda"], default="cpu")
    b.add_argument(
        "--repeat", type=int, default=3, help="Nombre de passages par moteur"
    )
    b.add_argument(
        "--resume",
        action="store_true",
        help="Reprendre aux passages integralement valides",
    )
    c = sub.add_parser(
        "compare", help="Recalcul des regimes a partir de la V2 deja obtenue"
    )
    c.add_argument("--study", type=Path, default=Path("runs/opt2"))
    c.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    c.add_argument(
        "--legs", type=Path, help="CSV facultatif de cotations complementaires reelles"
    )
    for q in (b, c):
        q.add_argument("--out", type=Path, required=True)
        q.add_argument("--workers", type=int, default=8)
        q.add_argument("--gpu-id", type=int, default=0)
        q.add_argument("--quiet", action="store_true")
    s = sub.add_parser("status", help="Lire la progression du benchmark")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--watch", action="store_true")
    v = sub.add_parser("verify", help="Recalcul independant des scores et controles")
    v.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Sortie de compare, de bench ou dossier de passage",
    )
    a = p.parse_args()
    if a.command == "status":
        watch(a.out, a.watch)
        return 0
    for k in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[k] = "1"
    if a.command == "verify":
        from verify3 import verify

        return verify(a.out.resolve())
    if not 1 <= a.workers <= 61 or a.gpu_id < 0 or getattr(a, "repeat", 1) < 1:
        p.error("workers 1..61, gpu-id >= 0 et repeat >= 1")
    if a.command == "bench":
        return bench(a)
    from pipeline import child

    if not (a.study / "run.json").is_file():
        p.error("--study doit designer le dossier V2 contenant run.json")
    if a.out.exists() and any(a.out.iterdir()):
        p.error("Le dossier de sortie est non vide")
    if (
        a.out.resolve() == a.study.resolve()
        or a.study.resolve() in a.out.resolve().parents
    ):
        p.error("Utiliser un dossier de sortie externe a la V2")
    seconds = child(
        "comparaison",
        a.out.resolve(),
        a.device,
        a.gpu_id,
        a.workers,
        a.quiet,
        a.study.resolve(),
        a.legs.resolve() if a.legs else None,
    )
    print(f"Comparaison seule {seconds:.2f} s. Duree exclue du benchmark complet.")
    return 0 if read(a.out / "bilan.json")["archive_match_1e5"] else 2


if __name__ == "__main__":
    sys.exit(main())
