"""TXO. Calibration, ablation of historical smile moments and paired inference."""

from env2 import (
    pd,
    tag,
    key,
    Engine,
    Path,
    sha,
    read,
    dump,
    CASES,
    data,
    observations,
    time,
    tqdm,
    pool_map,
)
from importlib.metadata import version
import argparse, hashlib, sys, platform, json
import replay, blend, regular, evaluation
import inputs, timing, svi, opt
from better_dupire import __version__

ROOT = Path(__file__).resolve().parent


def signature(raw, args, win):
    h = hashlib.sha256()
    for p in sorted(ROOT.rglob("*.py")):
        h.update(p.relative_to(ROOT).as_posix().encode())
        h.update(p.read_bytes())
    return dict(
        command=args.command,
        version=__version__,
        code=h.hexdigest(),
        device=args.device,
        gpu_id=args.gpu_id,
        system=platform.platform(),
        python=sys.version,
        packages={x: version(x) for x in ["numpy", "scipy", "pandas", "quadprog"]},
        files={
            n: sha(raw / n)
            for n in [
                "prior.json",
                "selected.json",
                "protocol.json",
                "monthly_prices.csv.gz",
                "validation_sparse.csv",
                "validation_distributed.csv",
            ]
        },
        state=sha(raw.parent / "courbes" / "windows.npz") if win else None,
    )


def stage(out, n, total, txt, t):
    status = dict(
        step=n, total=total, title=txt, elapsed_s=round(time.perf_counter() - t, 3)
    )
    dump(out / "status.json", status)
    with (out / "events.jsonl").open("a", encoding="utf8") as w:
        w.write(json.dumps(status) + "\n")
    print(f"[{n:02}/{total:02}] {txt}", flush=True)


def run(args, raw):
    out = args.out
    if (
        out.resolve() in (raw.resolve(), raw.parent.resolve())
        or raw.resolve() in out.resolve().parents
    ):
        raise ValueError("Source et destination distinctes requises")
    out.mkdir(exist_ok=True, parents=True)
    full = args.command == "study"
    total = 10 if full else 3
    win = raw.name == "native" and (raw.parent / "courbes" / "windows.npz").exists()
    start = time.perf_counter()
    sig = signature(raw, args, win)
    if any(out.iterdir()):
        if (
            not args.resume
            or (out / "run.json").exists()
            or not (out / "signature.json").is_file()
            or sig != read(out / "signature.json")
        ):
            raise ValueError(
                "Utiliser un dossier neuf ou --resume pour la meme etude interrompue"
            )
    else:
        dump(out / "signature.json", sig)

    def step(n, t):
        stage(out, n, total, t, start)

    cache = out / "cache"
    step(1, "Integrite 1.0.0, dates, masques, source Windows")
    _, val, all_test = data()
    test = [f for f in all_test if f.case in CASES]
    ref = replay.check(raw, test)
    base = read(raw / "selected.json")
    prior = read(raw / "prior.json")
    if prior["last"] >= 20230101 or prior["first"] < 20180101:
        raise ValueError("Prior dates")
    for c in CASES:
        rows = pd.read_csv(raw / f"validation_{c}.csv", float_precision="round_trip")
        if len(rows) != 25 or opt.select(rows.to_dict("records")).to_dict() != base[c]:
            raise ValueError("Invalid base selection")
    anchors = inputs.anchor(raw.parent, all_test) if full and win else None
    step(2, "Moteur natif et volatilites visibles")
    e = Engine(args.device, args.gpu_id)
    hw = e.verify()
    if args.device == "cuda" and not e.gpu:
        raise RuntimeError("CUDA absent")
    print("Moteur", hw, flush=True)
    count = timing.Counter()
    count.start()
    try:

        def observe(folds):
            return {
                tag(key(f)): observations(f.train, e)
                for f in tqdm(
                    folds,
                    desc="IV " + args.device,
                    dynamic_ncols=True,
                    disable=args.quiet,
                    unit="carnet",
                )
            }

        if full:
            vo = observe(val)
            step(3, "Rejeu du premier affinage GP sur 2023-2024")
            old_stats, old = opt.tune(
                val, vo, prior, base, e, cache / "orig", args.quiet
            )
            old_stats.to_csv(out / "validation_v1.csv", index=False)
            step(4, "Apprentissage 2023, projection 2024, ajustement final 2023-2024")
            ready = cache / "selection_gp.json"
            if not ready.exists():
                sel, members, grid = blend.train(val, vo, prior, base, e, args.quiet)
                members.to_csv(out / "members.csv", index=False)
                grid.to_csv(out / "projection.csv", index=False)
                dump(ready, sel)
            sel = read(ready)
            step(5, "Validation des dix regularisations SVI sparse")
            fitstats, pen = regular.tune(
                val, vo, prior, args.workers, cache / "vr", args.quiet
            )
            fitstats.to_csv(out / "validation_svi.csv", index=False)
            dump(
                out / "selection.json",
                dict(
                    v2=sel,
                    v1={k: v.to_dict() for k, v in old.items()},
                    svi=pen,
                    calibration_end=20241231,
                    prior=prior,
                    seed=7761918,
                ),
            )
            print("Reglages figes SHA-256", sha(out / "selection.json"), flush=True)
        else:
            old = None
        step(6 if full else 3, "Recalcul independant avec et sans historique")
        obs = observe(all_test if full else test)
        frame = replay.ablation(test, obs, prior, base, e, ref, out, old, args.quiet)
        if full:
            step(7, "Filtrage causal et projection sur le test 2025-2026")
            pred, laws, checks, states = blend.test_models(
                test, obs, sel, prior, e, args.quiet
            )
            checks.to_csv(out / "surfaces.csv", index=False)
            states.to_csv(out / "states.csv", index=False)
            step(8, "SVI brut multidepart, historique et regularise")
            jobs = inputs.svi_jobs(all_test, obs, prior, anchors)
            fits = pool_map(
                svi.job_svi,
                jobs,
                args.workers,
                "SVI et SVI_hist",
                cache / "sv",
                args.quiet,
            )
            reg = regular.calibrations(
                test, obs, prior, [pen], args.workers, cache / "reg", args.quiet
            )
            step(9, "Prix, ailes, convexite et controles des lois")
            table, sol = evaluation.assemble(
                frame, all_test, obs, pred, fits, anchors, reg
            )
            evaluation.export(out, table, sol, laws, args.quiet)
            step(10, "Comparaisons appariees et sensibilite aux blocs")
            evaluation.infer(out, table, args.quiet)
    finally:
        count.save(out / "calls.json")
    info = dict(
        completed=True,
        command=args.command,
        engine=hw,
        windows_export=win,
        workers=args.workers,
        elapsed_s=time.perf_counter() - start,
        resume=args.resume,
        files={
            f.name: sha(f)
            for f in sorted(out.glob("*"))
            if f.is_file() and f.name not in ["status.json", "events.jsonl", "run.json"]
        },
    )
    dump(out / "run.json", info)
    step(total, "Termine")
    print("Sortie", out.resolve(), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["study", "ablation"])
    p.add_argument("--source", type=Path, default=Path("runs/win"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--gpu-id", type=int, default=0)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()
    if not 1 <= a.workers <= 61 or a.gpu_id < 0:
        p.error("workers 1..61, gpu-id >=0")
    with replay.native(a.source) as raw:
        run(a, raw)


if __name__ == "__main__":
    main()
