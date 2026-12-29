"""Build one chronological comparison, optionally resume completed chunks."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from importlib.metadata import version
import hashlib, json, multiprocessing as mp, os, platform, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import __version__, Engine, Config
from .experiment import collect_dates, finish_day, later, monthly_day, paper_day, wing
from .market import DATA, load_quotes, monthly, paper, split, verify_data
from .optimize import candidates, evaluate_candidate, prepare, select
from .prior import historic, learn
from .scoring import bootstrap, summarize
from .commands import add_commands, operation
from .progress import Progress, save_csv, write_json


def positive(s):
    i = int(s)
    if i <= 0:
        raise argparse.ArgumentTypeError("positive integer required")
    return i


def parser():
    p = argparse.ArgumentParser(prog="better-dupire")
    sub = p.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="Optimisation et tests de pricing")
    doctor = sub.add_parser(
        "doctor", help="Tests natifs, compilation et comparaison numerique"
    )
    status = sub.add_parser("status", help="Etat de la commande, sans charger les prix")
    for a in [run, doctor]:
        a.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        a.add_argument("--gpu-id", type=int, default=0)
    doctor.add_argument(
        "--compile-ptx", action="store_true", help="Compilation sm_86 sans GPU"
    )
    for a in [run, status]:
        a.add_argument("--out", type=Path, default=Path("runs/dupire"))
    run.add_argument(
        "--mode",
        choices=["full", "replay", "quick"],
        default="full",
        help="full refait optimisation, replay utilise les parametres fournis, quick extrait 10 dates",
    )
    run.add_argument("--workers", type=positive, default=min(4, os.cpu_count() or 1))
    run.add_argument("--bootstrap", type=positive, default=3000)
    run.add_argument("--block", type=positive, default=20)
    run.add_argument("--seed", type=int, default=7761918)
    run.add_argument("--nodes", type=positive, default=1001)
    run.add_argument("--steps-per-day", type=positive, default=16)
    run.add_argument(
        "--no-ah", action="store_true", help="Ne pas executer Andreasen-Huge"
    )
    run.add_argument("--no-progress", action="store_true")
    run.add_argument("--resume", action="store_true")
    status.add_argument("--watch", action="store_true")
    add_commands(sub, positive)
    return p


def watch(args):
    while True:
        state = json.loads((args.out / "status.json").read_text(encoding="utf-8"))
        print(
            f"[{state['stage']:02}/{state['stages']:02}] {state['status']}  {state['title']}  "
            f"{state['done']}/{state['total']} ({state['stage_pct']} %)  {state['detail']}  "
            f"ETA etape {state['stage_eta_s']} s  total ecoule {state['elapsed_s']} s  "
            f"maj {state['updated_utc']}",
            flush=True,
        )
        if not args.watch or state["status"] in ("complete", "failed", "interrupted"):
            break
        time.sleep(2)


def groups(books, case):
    return [f for day, b in books if (f := split(day, b, case)) is not None]


def tune(folds, e, prior, case, prog, cache, mode):
    if mode != "full":
        return Config.selected(case)
    grid = list(candidates())
    rows = []
    with prog.stage("Optimisation " + case, len(grid), "config") as tick:
        data = prepare(folds, e)
        for j, cfg in enumerate(grid):
            dest = cache / f"val_{case}_{j:02}.json"
            if dest.exists():
                res = json.loads(dest.read_text())
            else:
                res = evaluate_candidate(cfg, data, e, prior)
                write_json(dest, res)
            rows.append(res)
            tick(1, f"RMSE min {min(r['rmse'] for r in rows):.5f}")
    save_csv(pd.DataFrame(rows), prog.path / f"validation_{case}.csv")
    return select(rows)


def monthly_test(folds, case, cfg, e, prior, prog, cache, ah, pool, workers):
    byday = collect_dates(folds)
    dates = sorted(byday)
    parts, audits = [], []
    with prog.stage("Test TXO " + case, len(dates), "jour") as tick:
        for j in range(0, len(dates), 32):
            batch = dates[j : j + 32]
            dest = cache / f"test_{case}_{j:04}.csv.gz"
            other = cache / f"audit_{case}_{j:04}.csv"
            if dest.exists() and other.exists():
                parts.append(pd.read_csv(dest, float_precision="round_trip"))
                audits.extend(
                    pd.read_csv(other, float_precision="round_trip").to_dict("records")
                )
                tick(len(batch), f"reprise {batch[-1]}")
                continue
            buf = deque()
            values, checks = [], []

            def take():
                day, job = buf.popleft()
                out, check, surface = finish_day(job, cfg, e, prior)
                if day == dates[-1]:
                    surface.save(prog.path / f"surface_{case}.json")
                values.extend(out)
                checks.append(check)
                tick(1, day)

            for day in batch:
                buf.append((day, monthly_day(byday[day], cfg, e, prior, ah, pool)))
                if len(buf) >= 2 * workers:
                    take()
            while buf:
                take()
            v = pd.concat(values, ignore_index=True)
            save_csv(v, dest)
            save_csv(pd.DataFrame(checks), other)
            parts.append(v)
            audits.extend(checks)
    return pd.concat(parts, ignore_index=True), pd.DataFrame(audits)


def run(args, prog, cache):
    out = args.out
    full = args.mode == "full"
    ah = not args.no_ah
    with prog.stage("Moteur natif et donnees", 3) as tick:
        engine = Engine(args.device, args.gpu_id)
        native = engine.verify()
        tick(1, native["device"])
        if ah:
            try:
                import QuantLib  # noqa: F401
            except ImportError:
                raise RuntimeError("Install .[bench] or specify --no-ah")
        verified = verify_data()
        tick(1, f"{verified} fichiers verifies")
        df = load_quotes()
        tick(1, f"{len(df)} lignes")
    with prog.stage("Selection des contrats", 3) as tick:
        train = list(monthly(df[df.date < 20230101])) if full else []
        tick(1, "2018-2022")
        val = (
            list(monthly(df[(df.date >= 20230101) & (df.date < 20250101)]))
            if full
            else []
        )
        tick(1, "2023-2024")
        test = list(monthly(df[df.date >= 20250101]))
        if args.mode == "quick":
            dates = np.unique([d for d, b in test])
            keep = set(dates[np.linspace(0, len(dates) - 1, 10, dtype=int)])
            test = [row for row in test if row[0] in keep]
        tick(1, f"{len(test)} carnets de test")
    if full:
        with prog.stage("Estimation des smiles historiques", len(train), "carnet"):
            prior = learn(train, engine, prog.walk)
    else:
        prior = historic()
    write_json(out / "prior.json", prior)
    cases = ["distributed", "sparse"]
    cfgs = {
        c: tune(groups(val, c), engine, prior, c, prog, cache, args.mode) for c in cases
    }
    write_json(out / "selected.json", {k: v.to_dict() for k, v in cfgs.items()})
    names = [
        "Dupire",
        "Black76",
        "PCHIP",
        "CubicIV",
        "SSVI",
        "SVI",
        "SVI_hist",
        "GP_raw",
    ] + (["AH"] if ah else [])
    pp, calibration = [], []
    with prog.stage("Rejeu SSRN et bornes du put", 8, "test") as tick:
        for f, ref in paper():
            cfg = cfgs["sparse" if len(f.train.k) == 10 else "distributed"]
            result, info = paper_day(f, ref, cfg, engine, prior, ah)
            pp.append(result)
            calibration.append(info)
            tick(1, f.case)
        write_json(out / "bounds.json", wing())
        tick(1, "K 42000")
    pp = pd.concat(pp, ignore_index=True)
    save_csv(pp, out / "paper_prices.csv")
    save_csv(pd.DataFrame(calibration), out / "anchors.csv")
    orig = ["Regime_orig", "Bass_orig", "Smooth_orig"]
    pstats = summarize(pp, names + orig)
    save_csv(pstats, out / "paper_metrics.csv")
    with prog.stage(
        "EDP Dupire et filtre de regimes", 54 * args.steps_per_day + 11, "pas"
    ) as tick:
        hh, diag = later(
            cfgs["sparse"], engine, prior, args.nodes, args.steps_per_day, tick
        )
    save_csv(hh, out / "later_prices.csv")
    write_json(out / "roundtrip.json", diag)
    lstats = summarize(hh, ["Dupire", "Filtered", *orig])
    save_csv(lstats, out / "later_metrics.csv")
    frames, checks = [], []
    # Each worker owns its QuantLib state. One CUDA context stays in the parent.
    with (
        ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"))
        if args.workers > 1
        else nullcontext(None)
    ) as pool:
        for c in cases:
            v, z = monthly_test(
                groups(test, c),
                c,
                cfgs[c],
                engine,
                prior,
                prog,
                cache,
                ah,
                pool,
                args.workers,
            )
            frames.append(v)
            checks.append(z)
    data = pd.concat(frames, ignore_index=True)
    summary = summarize(data, names)
    with prog.stage(
        "Bootstrap apparie par blocs", len(cases) * args.bootstrap, "tirage"
    ) as tick:
        pairs = bootstrap(data, names, args.bootstrap, args.block, args.seed, tick)
    with prog.stage("Export des prix et diagnostics", 4, "lot") as tick:
        save_csv(data, out / "monthly_prices.csv.gz")
        tick(1, "prix")
        save_csv(pd.concat(checks, ignore_index=True), out / "audit.csv")
        tick(1, "arbitrage")
        save_csv(summary, out / "monthly_metrics.csv")
        save_csv(pairs, out / "comparisons.csv")
        years = summarize(
            data.assign(case=data.case + "_" + (data.date // 10000).astype(str)), names
        )
        save_csv(years, out / "years.csv")
        tick(1, "metriques")
        packages = ["numpy", "scipy", "pandas", "quadprog", "tqdm", "threadpoolctl"] + (
            ["QuantLib"] if ah else []
        )
        if engine.gpu:
            packages += ["nvidia-cuda-nvrtc-cu12"]
        write_json(
            out / "run.json",
            dict(
                version=__version__,
                python=sys.version,
                platform=platform.platform(),
                packages={p: version(p) for p in packages},
                native=native,
                raw_quotes=len(df),
                test_from=int(data.date.min()),
                test_to=int(data.date.max()),
                prior_books=prior["books"],
                elapsed_s=time.monotonic() - prog.start,
                mode=args.mode,
                workers=args.workers,
            ),
        )
        tick(1, "environnement")
    for t in [pstats[pstats.case == "five_train_only"], lstats, summary]:
        print(
            t[["case", "model", "n", "rmse", "mae", "inside_pct", "outside"]]
            .round(4)
            .to_string(index=False)
        )
    print(f"Resultats dans {out.resolve()}", flush=True)


def main(argv=None):
    a = parser().parse_args(argv)
    if a.cmd in {"price", "calibrate", "speed"}:
        return operation(a)
    if a.cmd == "status":
        return watch(a)
    if a.cmd == "doctor":
        print(json.dumps(Engine(a.device, a.gpu_id).verify(), indent=2))
        print(f"{verify_data()} fichiers verifies")
        if a.compile_ptx:
            from .gpu import compile_ptx

            print(f"compute_86 PTX {len(compile_ptx(86))} bytes")
        return
    if a.nodes < 101 or a.nodes % 2 == 0 or a.steps_per_day < 2:
        raise SystemExit("Odd nodes >=101, steps per day >=2")
    if a.workers > 61:
        raise SystemExit("Choose 1 to 61 workers")
    # Keep numerical libraries from launching nested thread pools on Windows.
    for key in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[key] = "1"
    a.out.mkdir(parents=True, exist_ok=True)
    meta = a.out / "protocol.json"
    signature = dict(
        version=__version__,
        methods_revision=2,
        data=hashlib.sha256((DATA / "manifest.json").read_bytes()).hexdigest(),
        **{
            k: v
            for k, v in vars(a).items()
            if k not in {"out", "workers", "no_progress", "resume"}
        },
    )
    if meta.exists():
        if not a.resume:
            raise SystemExit("Existing run. Choose another --out or use --resume")
        if json.loads(meta.read_text()) != signature:
            raise SystemExit("Incompatible resume. Choose a new --out")
    elif any(a.out.iterdir()):
        raise SystemExit(
            "Non-empty output directory without protocol. Choose a new --out"
        )
    else:
        write_json(meta, signature)
    cache = a.out / "checkpoints"
    cache.mkdir(exist_ok=True)
    prog = Progress(a.out, 11 if a.mode == "full" else 8, not a.no_progress)
    try:
        with threadpool_limits(limits=1):
            run(a, prog, cache)
        prog.log("complete")
    except BaseException as exc:
        prog.state["error"] = str(exc)
        prog.log("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed")
        raise


if __name__ == "__main__":
    main()
