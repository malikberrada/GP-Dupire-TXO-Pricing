"""Real-pair comparison over the complete TXO benchmark."""

import sys

sys.dont_write_bytecode = True
from base4 import (
    Path,
    HERE,
    IX,
    require,
    fingerprint,
    panels,
    paired_data,
    sha,
    dump,
    read,
    np,
    pd,
    eligible,
    direct_job,
    distance,
)
from routes4 import matching, extend
from equal4 import cpu_match, match_inputs, Engine
from source4 import Bundle
from stats4 import table
import episodes4
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from tqdm import tqdm
from threadpoolctl import threadpool_limits
import gzip, json, time, argparse, hashlib


def cached(out, group, name, fn, params, signature):
    file = out / "cache" / group / (name + ".json")

    def payload(x):
        return hashlib.sha256(
            json.dumps(x, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()

    if file.is_file():
        saved = read(file)
        require(
            saved["signature"] == signature
            and saved["digest"] == payload(saved["value"]),
            "Cache incompatible " + name,
        )
        return saved["value"]
    row = fn(*params)
    # Normalize numpy scalars in records before hashing.
    row = json.loads(json.dumps(row, default=lambda v: v.item(), allow_nan=False))
    dump(file, dict(signature=signature, digest=payload(row), value=row))
    return row


def jobs(pool, out, stage, tasks, signature, quiet):
    store = {}
    if pool:
        futures = {
            pool.submit(cached, out, stage, key, *value, signature): key
            for key, value in tasks.items()
        }
        stream = as_completed(futures)
    else:
        stream = tasks
    progress = tqdm(
        stream,
        total=len(tasks),
        desc=stage,
        unit="lot",
        disable=quiet,
        dynamic_ncols=True,
    )
    for i, x in enumerate(progress, 1):
        name = futures[x] if pool else x
        store[name] = (
            x.result() if pool else cached(out, stage, name, *tasks[name], signature)
        )
        if i == len(tasks) or i % 20 == 0 or len(tasks) < 50:
            dump(
                out / "status.json",
                dict(step=stage, done=i, total=len(tasks), last=name, finished=False),
            )
    return {n: store[n] for n in tasks}


def one(z, today, first):
    return extend(z, today, [], first)


def combine(plans, rows, equal, base, out):
    result = []
    census = []
    legs = []
    rejects = []
    controls = []
    for z in plans.values():
        row = rows[z.tag]
        parts = row["parts"]
        route = parts[0]["route"]
        for f in row["cv_failed"]:
            rejects.append(dict(case=z.case, date=z.date, days=z.days, **f))
        for i, part in enumerate(parts):
            ix = part["idx"]
            eq = equal[z.tag + "_" + str(i)]
            age = distance(z.date, part["start"])
            for k, quote in zip(part["strikes"], part["legs"], strict=True):
                legs.append(
                    dict(
                        case=z.case,
                        date=z.date,
                        days=z.days,
                        segment=i,
                        route=route,
                        source_date=part["start"],
                        expiry=z.expiry,
                        k=k,
                        call_bid=quote[0],
                        call_ask=quote[1],
                        put_bid=quote[2],
                        put_ask=quote[3],
                    )
                )
            controls.append(
                dict(
                    case=z.case,
                    date=z.date,
                    days=z.days,
                    segment=i,
                    route=route,
                    n=len(ix),
                    pairs=len(part["strikes"]),
                    iv_points=eq["iv_points"],
                    source_date=part["start"],
                    age=age,
                    d=part["d"],
                    f=part["f"],
                    strength=part["strength"],
                    fit_adjustment=part["min_midpoint_adjustment"],
                    max_outside=part["max_outside_points"],
                    retry=bool(part.get("retry")),
                    reval_d=part.get("forecast_d"),
                    reval_f=part.get("forecast_f"),
                    grid_error=max(abs(np.subtract(eq["matched"], eq["coarse"]))),
                )
            )
            for j, pt, m, l in zip(
                ix, part["pts"], eq["matched"], eq["coarse"], strict=True
            ):
                result.append(
                    (*z.key, z.k[j], z.cp[j], i, route, part["start"], age, pt, m, l)
                )
        census.append(
            dict(
                case=z.case,
                date=z.date,
                days=z.days,
                n=len(z.k),
                visible=len(z.visible),
                on_mask=row["observed"],
                eligible_today=row["available"],
                strict_state="missing_pair"
                if row["observed"] < len(z.visible)
                else row["direct"],
                route=route,
                segments=len(parts),
                max_age=max(distance(z.date, v["start"]) for v in parts),
            )
        )
    m = pd.DataFrame(
        result,
        columns=IX
        + [
            "segment",
            "route",
            "source_date",
            "age",
            "Regime_recalibre",
            "Dupire_commun",
            "Dupire_maillage_grossier",
        ],
    )
    m = base.merge(m, on=IX, how="inner", validate="one_to_one").rename(
        columns={
            "Dupire_v2": "Dupire_b3",
            "Regime_original": "Regime_strict_b3",
            "Regime_disponible": "Regime_disponible_b3",
        }
    )
    require(len(m) == len(base) and not m[IX].duplicated().any(), "Cibles manquantes")
    strict = m.route.eq("strict")
    known = m.route.isin(["strict", "visible"])
    require(
        np.array_equal(m.Regime_strict_b3.notna(), strict)
        and np.array_equal(m.Regime_disponible_b3.notna(), known),
        "Populations JCF 3 incompatibles",
    )
    # Retain the measured baseline on the exact rows it covered. The refit column is never replaced.
    m["Regime_continuite"] = m.Regime_disponible_b3.fillna(m.Regime_recalibre)
    m["ecart_recalibration"] = (m.Regime_disponible_b3 - m.Regime_recalibre).abs()
    require(
        np.isfinite(
            m[["Dupire_b3", "Dupire_commun", "Regime_continuite", "Regime_recalibre"]]
        )
        .all()
        .all(),
        "Couverture incomplète",
    )
    return m, {
        "carnets": pd.DataFrame(census),
        "paires": pd.DataFrame(legs),
        "plis_rejetes": pd.DataFrame(rejects),
        "calibrations": pd.DataFrame(controls),
        "ecarts_refit": m[m.ecart_recalibration > 1e-5].copy(),
    }


def software():
    import scipy

    return dict(
        python=sys.version.split()[0],
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
        engine=fingerprint(),
        code=hashlib.sha256(
            "".join(sha(f) for f in sorted(HERE.glob("*.py"))).encode()
        ).hexdigest(),
    )


def study(a):
    t0 = time.monotonic()
    out = a.out
    require(a.workers > 0, "workers doit être positif")
    require(
        not out.exists() or not any(out.iterdir()) or a.resume,
        "Dossier non vide. Utiliser --resume ou une nouvelle sortie.",
    )
    print("[1/7] Source du benchmark et moteurs", flush=True)
    source = Bundle(a.source, a.run)
    cfg = source.config()
    info = dict(
        source=source.digest,
        passage=source.name,
        device=a.device,
        gpu_id=a.gpu_id,
        scale=a.scale,
        software=software(),
    )
    spec = out / "session.json"
    if out.exists() and any(out.iterdir()):
        require(
            spec.is_file() and read(spec) == info,
            "Reprise refusée. Configuration ou code différent.",
        )
    else:
        dump(spec, info)
    signature = sha(spec)
    a.started = True
    dump(out / "status.json", dict(step="Vérification du moteur", finished=False))
    engine = Engine(a.device, a.gpu_id)
    device = engine.verify()
    require(bool(engine.gpu) == (a.device == "cuda"), "Moteur inattendu")
    print(device, "|", source.name, flush=True)
    df, plans, truth = panels()
    chain, track = paired_data(df)
    dump(
        out / "status.json",
        dict(step="Calibration des paires visibles", finished=False),
    )
    print("[2/7] Calibration originale sur toutes les paires visibles", flush=True)
    tasks = {}
    for z in plans.values():
        market = eligible(z, chain, z.date)
        tasks[z.tag] = (
            direct_job,
            (z, {k: market[k] for k in z.visible if k in market}),
        )
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        first = jobs(pool, out, "initial", tasks, signature, a.quiet)
        dump(
            out / "status.json", dict(step="Préparation des extensions", finished=False)
        )
        print(
            "[3/7] Recherche de paires observées et filtre temporel original",
            flush=True,
        )
        ready = {}
        tasks = {}
        for z in plans.values():
            r = first[z.tag]
            if r["status"] == "ok":
                ready[z.tag] = one(z, eligible(z, chain, z.date), r)
            else:
                tasks[z.tag] = (extend, (z, *matching(z, chain, track, plans), r))
        ready.update(jobs(pool, out, "extensions", tasks, signature, a.quiet))
        rows = {z.tag: ready[z.tag] for z in plans.values()}
        dump(
            out / "status.json", dict(step="Dupire à données communes", finished=False)
        )
        print("[4/7] Dupire sur les mêmes paires et le même portage", flush=True)
        tasks = {}
        special = {}
        for z in plans.values():
            for i, part in enumerate(rows[z.tag]["parts"]):
                job = z.tag + "_" + str(i)
                # Dupire receives the actual quotes and carry. No regime predictions.
                clean = {
                    n: part[n]
                    for n in [
                        "start",
                        "idx",
                        "strikes",
                        "legs",
                        "d",
                        "f",
                        "elapsed",
                        "forecast_f",
                        "forecast_d",
                    ]
                    if n in part
                }
                if a.device == "cpu" and clean["start"] < z.date:
                    special[job] = (cpu_match, (z, clean, cfg, a.scale))
                else:
                    tasks[job] = (match_inputs, (z, clean, cfg, engine, a.scale))
        eq = jobs(None, out, "dupire", tasks, signature, a.quiet)
        if special:
            eq.update(jobs(pool, out, "edp", special, signature, a.quiet))
    print(
        "[5/7] Rejeu des sept masques et des deux épisodes, puis appariement",
        flush=True,
    )
    dump(
        out / "status.json",
        dict(step="Rejeu du papier et des onze séances", finished=False),
    )
    extra = episodes4.replay(cfg, engine, a.quiet)
    base = source.reference(truth)
    m, files = combine(plans, rows, eq, base, out)
    files.update(extra)
    files["autres_tests"] = episodes4.audit(extra, source)
    files["couverture"] = (
        files["carnets"]
        .groupby(["case", "route"], as_index=False)
        .agg(books=("n", "size"), prices=("n", "sum"), delay=("max_age", "max"))
    )
    print(files["couverture"].to_string(index=False), flush=True)
    dump(out / "status.json", dict(step="Statistiques et bootstrap", finished=False))
    print("[6/7] Mesures par protocole et intervalles par blocs", flush=True)
    files.update(table(m, a.quiet))
    for name, frame in files.items():
        frame.to_csv(out / (name + ".csv"), index=False)
    m.to_csv(out / "prix.csv.gz", index=False)
    with gzip.open(out / "ajustements.json.gz", "wt", encoding="utf-8") as h:
        json.dump(rows, h, allow_nan=False, default=lambda x: x.item())
    dump(
        out / "status.json",
        dict(step="Vérification des cotations et des prix", finished=False),
    )
    print("[7/7] Contrôle des cotations et des prix", flush=True)
    from check4 import verify

    summary = verify(out, source, False, True, True, a.quiet)
    summary.update(
        engine=device,
        seconds_this_run=time.monotonic() - t0,
        resumed=a.resume,
        workers=a.workers,
    )
    dump(out / "bilan.json", summary)
    dump(
        out / "empreintes.json",
        {
            f.name: sha(f)
            for f in sorted(out.iterdir())
            if f.is_file() and f.name not in ("empreintes.json", "status.json")
        },
    )
    dump(out / "status.json", dict(step="Fin", finished=True, summary=summary))
    print(
        files["scores"]
        .query('scope=="full"')[
            ["case", "design", "n", "rmse_v2", "rmse_ref", "gain_pct"]
        ]
        .round(6)
        .to_string(index=False)
    )
    print(json.dumps(summary, indent=2), flush=True)
    print("Dossier", out.resolve())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for what in ("study", "verify", "status"):
        k = sub.add_parser(what)
        k.add_argument("--out", type=Path, default=Path("runs/j4"))
        if what == "status":
            k.add_argument("--watch", action="store_true")
            continue
        if what == "verify":
            k.add_argument(
                "--quick",
                action="store_true",
                help="Sans réévaluation de la loi à intensité fixée",
            )
        k.add_argument(
            "--source", type=Path, default=HERE.parents[1] / "reference/windows/01cu-1"
        )
        k.add_argument(
            "--run", default="auto", help="nom du passage, par défaut premier CUDA"
        )
        if what == "study":
            k.add_argument("--device", default="cpu", choices=["cuda", "cpu"])
            k.add_argument("--gpu-id", type=int, default=0)
            k.add_argument("--workers", type=int, default=6)
            k.add_argument(
                "--scale",
                type=int,
                choices=[2, 4],
                default=4,
                help="raffinement de l’EDP",
            )
            k.add_argument("--resume", action="store_true")
            k.add_argument("--quiet", action="store_true")
    a = p.parse_args()
    if a.cmd == "status":
        while True:
            f = a.out / "status.json"
            state = read(f) if f.is_file() else {"step": "Préparation"}
            print(json.dumps(state, ensure_ascii=False), flush=True)
            if not a.watch or state.get("finished"):
                return
            time.sleep(3)
    elif a.cmd == "study":
        try:
            study(a)
        except (Exception, KeyboardInterrupt) as exc:
            # An invalid invocation or an incompatible resume must not alter existing results.
            if getattr(a, "started", False):
                dump(
                    a.out / "status.json",
                    dict(
                        step="Interruption",
                        finished=True,
                        error=type(exc).__name__ + " " + str(exc),
                    ),
                )
            raise
    else:
        from check4 import verify

        print(
            json.dumps(
                verify(a.out, Bundle(a.source, a.run), True, True, not a.quick),
                indent=2,
            )
        )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
