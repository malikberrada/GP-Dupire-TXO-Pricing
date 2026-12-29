"""Coverage and pricing on the frozen TXO masks. Only visible quotes reach calibration."""

from dataclasses import replace
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from common import data, CASES, key, tag, dump, read, sha, pool_map
from better_dupire import Engine
from better_dupire.prior import observations
import audit
import blend
import episodes
import regimes

KEY = ["case", "date", "days", "k", "cp"]
MODELS = ["Regime_original", "Regime_disponible", "Regime_parite", "Regime_complet"]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def prepare(study, folds, engine, quiet):
    meta = read(study / "run.json")
    check(meta["completed"] and meta["command"] == "study", "Etude V2 incomplete")
    for name in ["selection.json", "predictions.csv.gz", "signature.json"]:
        check(
            sha(study / name) == meta["files"][name],
            "Empreinte V2 incompatible " + name,
        )
    cfg = read(study / "selection.json")
    check(
        cfg["prior"]["last"] < 20230101 and cfg["calibration_end"] == 20241231,
        "Dates V2",
    )
    m = pd.read_csv(study / "predictions.csv.gz", float_precision="round_trip")
    audit.check_table(m, ["Dupire_v2"])
    m = m[KEY + ["f", "d", "bid", "ask", "Dupire_v2"]].reset_index(drop=True)
    indices = m.groupby(KEY[:3], sort=False).indices
    check(set(indices) == set(map(key, folds)), "Carnets inconnus")
    # Repeat the causal prediction with only the visible books. Validate exactly
    # which prices are being scored, even for an existing Windows study.
    states = {}
    previous = {}
    maxdiff = 0.0
    from sanos import dates

    for g in tqdm(
        dates(folds).values(),
        desc="Verification V2 par seance",
        unit="jour",
        disable=quiet,
    ):
        c = g[0].case
        check(g[0].day > previous.get(c, 0), "Ordre des dates")
        previous[c] = g[0].day
        bs = [x.train for x in g]
        ob = [observations(b, engine) for b in bs]
        sls, _, _ = blend.fit_day(
            bs, ob, cfg["v2"][c]["all"], cfg["prior"], engine, states.setdefault(c, {})
        )
        for f, sl in zip(g, sls):
            q = m.iloc[indices[key(f)]]
            b = f.test
            check(
                all(
                    np.array_equal(q[col].to_numpy(), getattr(b, col))
                    for col in ["k", "cp", "bid", "ask"]
                ),
                "Prix ou masque modifie " + tag(key(f)),
            )
            check(
                max(abs(q.f - b.f).max(), abs(q.d - b.d).max()) <= 1e-10,
                "Portage modifie",
            )
            diff = float(np.max(abs(q.Dupire_v2.to_numpy() - sl.price(b.k, b.cp))))
            check(
                np.isfinite(diff) and diff <= 1e-5,
                "Dupire V2 non reproduit " + tag(key(f)),
            )
            maxdiff = max(maxdiff, diff)
    return cfg, m, indices, maxdiff


def visible(f, lookup):
    """Select observed complete pairs on train strikes only, withholding both legs of every test strike."""
    b = f.train
    c, day, n = key(f)
    check(not np.intersect1d(b.k, f.test.k).size, "Strike cache present")
    keep = []
    absent = []
    for i, (k, cp, bid, ask) in enumerate(zip(b.k, b.cp, b.bid, b.ask)):
        check(
            lookup.get((day, n, k, int(cp))) == (bid, ask), "Jambe visible incompatible"
        )
        missing = (day, n, k, -int(cp))
        other = lookup.get(missing)
        if other is not None and 0 <= other[0] <= other[1] and np.isfinite(other).all():
            keep.append(i)
        else:
            absent.append(missing)
    pairs = regimes.pairs(replace(f, train=b.select(keep)), lookup) if keep else []
    check(len(pairs) == len(keep), "Paires perdues")
    return pairs, absent


def calibrated(job):
    """Identical calls on observed and parity data. A numerical retry keeps the same KL constraints."""
    if len(job[0]) < 3:
        return dict(status="less_than_three_pairs")
    result = regimes.strict(job)
    if result["status"].endswith("_numerical"):
        first = result
        result = regimes.retry(job)
        result.update(
            retry=True,
            first_status=first["status"],
            first_reason=first.get("reason", ""),
        )
    if result["status"] == "ok":
        values = np.asarray(result["pts"])
        check(
            values.shape == job[3].shape and np.isfinite(values).all(), "Erreur de prix"
        )
    return result


def supplement(lookup, missing, path):
    """Only allow a source-tagged, otherwise missing, companion of a visible quote."""
    keys = KEY[1:]
    allowed = set(missing[keys].itertuples(index=False, name=None))
    table = pd.read_csv(path, float_precision="round_trip")
    needed = keys + ["bid", "ask", "source"]
    check(
        set(table.columns) == set(needed) and len(table) > 0,
        "Colonnes attendues " + ",".join(needed),
    )
    check(
        not table.duplicated(keys).any() and not table.isna().any().any(),
        "Doublon ou cellule vide",
    )
    check(np.isfinite(table[needed[:-1]].to_numpy(float)).all(), "Donnee non finie")
    additions = {}
    for d, n, k, cp, bid, ask, src in table[needed].itertuples(index=False, name=None):
        ix = (d, n, k, cp)
        check(
            ix in allowed and ix not in lookup, "Cle interdite ou deja cotee " + str(ix)
        )
        check(
            0 <= bid <= ask and ask > 0 and str(src).strip(),
            "Prix ou provenance manquante",
        )
        additions[ix] = (float(bid), float(ask))
    lookup.update(additions)
    return table


def jobs_for(folds, lookup):
    jobs = {}
    details = {}
    missing = []
    for f in folds:
        a = tag(key(f))
        obs, lost = visible(f, lookup)
        details[a] = (len(obs), len(lost))
        for d, n, k, cp in lost:
            missing.append(dict(case=f.case, date=d, days=n, k=k, cp=cp))
        # No test bid or ask is sent to the worker.
        jobs["obs_" + a] = (obs, None, None, f.test.k, f.test.cp)
        jobs["par_" + a] = (
            regimes.parity_pairs(f.train),
            f.train.d,
            f.train.f,
            f.test.k,
            f.test.cp,
        )
    return jobs, details, pd.DataFrame(missing, columns=KEY)


def allocate(real, parity, missing):
    available = real["status"] == "ok"
    strict = available and missing == 0
    route = "original" if strict else ("paires_disponibles" if available else "parite")
    check(
        parity["status"] == "ok",
        "Parite non calibrable, couverture incomplete. " + str(parity),
    )
    return route, [
        real["pts"] if strict else np.nan,
        real["pts"] if available else np.nan,
        parity["pts"],
        real["pts"] if available else parity["pts"],
    ]


def assemble(folds, table, ids, details, results):
    books = []
    full = np.full((len(table), 4), np.nan)
    routes = np.empty(len(table), dtype=object)
    for f in folds:
        name = tag(key(f))
        c, d, n = key(f)
        ix = ids[key(f)]
        have, lost = details[name]
        real = results["obs_" + name]
        parity = results["par_" + name]
        route, prices = allocate(real, parity, lost)
        for j, p in enumerate(prices):
            full[ix, j] = p
        routes[ix] = route
        books.append(
            dict(
                case=c,
                date=d,
                days=n,
                n=len(ix),
                visible=have + lost,
                pairs=have,
                missing=lost,
                strict_status="missing_pair" if lost else real["status"],
                observed_status=real["status"],
                parity_status=parity["status"],
                route=route,
                reason=real.get("reason", ""),
                observed_strength=real.get("strength"),
                observed_f=real.get("f"),
                observed_d=real.get("d"),
                observed_retry=real.get("retry", False),
                parity_strength=parity.get("strength"),
                parity_retry=parity.get("retry", False),
            )
        )
    table = table.copy()
    table[MODELS] = full
    table["route"] = routes
    check(
        np.isfinite(full[:, 2:]).all() and pd.notna(routes).all(),
        "Couverture incomplete",
    )
    check(
        np.array_equal(np.isfinite(full[:, 0]), routes == "original"),
        "Etiquette incorrecte",
    )
    check(
        np.array_equal(np.isfinite(full[:, 1]), routes != "parite"),
        "Etiquette incorrecte",
    )
    return table, pd.DataFrame(books)


def run(args):
    import scores3

    out = args.out

    def step(i, txt):
        print(f"[Regimes {i}/6] {txt}", flush=True)
        dump(out / "status.json", dict(title=txt, step=i, total=6))

    step(1, "Controles des entrees et recalcul V2")
    e = Engine(args.device, args.gpu_id)
    hw = e.verify()
    check(bool(e.gpu) == (args.device == "cuda"), "Moteur incorrect")
    df, _, all_folds = data()
    folds = [f for f in all_folds if f.case in CASES]
    cfg, m, indices, drift = prepare(args.study, folds, e, args.quiet)
    step(2, "Recalcul original du papier et des trajectoires temporelles")
    first, later = episodes.extra(cfg, e, args.quiet)
    errors = {}
    for name, frame in [("papier", first), ("temporel", later)]:
        frame.to_csv(out / (name + ".csv"), index=False)
        errors[name] = float(abs(frame.Regime_original - frame.ref_archive).max())
        print(
            f"{name} | {len(frame)} prix | ecart max original / archive {errors[name]:.3g}",
            flush=True,
        )
    step(3, "Inventaire des paires visibles et des jambes absentes")
    lookup = regimes.real_quotes(df)
    jobs, details, missing = jobs_for(folds, lookup)
    template = missing[KEY[1:]].drop_duplicates().assign(bid="", ask="", source="")
    template.to_csv(out / "complements_modele.csv", index=False)
    supplied = None
    if args.legs:
        extra = supplement(lookup, missing, args.legs)
        supplied = dict(n=len(extra), sha256=sha(args.legs), verified_by_provider=False)
        extra.to_csv(out / "complements_utilises.csv", index=False)
        jobs, details, missing = jobs_for(folds, lookup)
    missing.to_csv(out / "jambes_absentes.csv", index=False)
    step(4, "Calibration sur les paires observees et comparaison separee par parite")
    raw = pool_map(
        calibrated, jobs, args.workers, "Calibrations Regime", None, args.quiet
    )
    with gzip.open(out / "ajustements.json.gz", "wt", encoding="utf8") as w:
        json.dump(raw, w, allow_nan=False, default=lambda x: x.item())
    step(5, "Appariement, couverture et bornes sur tous les contrats")
    monthly, books = assemble(folds, m, indices, details, raw)
    books.to_csv(out / "carnets.csv", index=False)
    monthly.to_csv(out / "mensuel.csv.gz", index=False)
    step(6, "Intervalles par blocs et controles de reproduction")
    scores3.tables(out, monthly, books, first, later, args.quiet)
    info = dict(
        device=hw,
        models=MODELS,
        supplemental_quotes=supplied,
        books=len(books),
        monthly=len(monthly),
        paper=len(first),
        later=len(later),
        strict=int((books.route == "original").sum()),
        available=int((books.route != "parite").sum()),
        complete=int(monthly.Regime_complet.notna().sum()),
        drift_v2=drift,
        drift_original=errors,
        archive_match_1e5=max(errors.values()) <= 1e-5,
        sha_terminal=sha(Path(__file__).parent / "origin" / "terminal.py"),
        sha_selection=sha(args.study / "selection.json"),
        sha_predictions=sha(args.study / "predictions.csv.gz"),
    )
    dump(out / "bilan.json", info)
    dump(out / "status.json", dict(title="Termine", step=6, total=6))
    if not info["archive_match_1e5"]:
        print(
            "ATTENTION. Ecart avec la reference du papier, voir bilan.json", flush=True
        )
    print("Sortie", out.resolve(), flush=True)
