"""Audit hors chronomètre des couvertures, prix appariés et mesures."""

import gzip
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from report import read, check, compare_files, inspect_trial, seal, speed, FILES, TOL


def frame(p):
    return pd.read_csv(p, float_precision="round_trip")


def near(a, b, what):
    check(np.isfinite(a) and np.isfinite(b) and abs(a - b) <= 1e-8, what)


def block_check(m, r):
    """Independent block sums via prefix differences on a doubled time series."""
    g = m[m.case.eq(r.case) & m[r.ref].notna()]
    y = (g.bid + g.ask) / 2
    daily = (
        g[["Dupire_v2", r.ref]].sub(y, axis="index").pow(2).groupby(g.date).sum().values
    )
    n = len(daily)
    check(n == r.dates and r.seed == 7761918 and r.family == 8, "Protocole de tirage")
    prefix = np.vstack([np.zeros((1, 2)), np.cumsum(np.vstack([daily, daily]), axis=0)])
    count = (n + r.block - 1) // r.block
    start = np.random.default_rng(r.seed).integers(n, size=(r.reps, count))
    sizes = np.full(count, r.block)
    sizes[-1] = n - r.block * (count - 1)
    total = (prefix[start + sizes] - prefix[start]).sum(axis=1)
    dist = 100 * (1 - np.sqrt(total[:, 0] / total[:, 1]))
    expected = np.quantile(dist, [0.025, 0.975, 0.025 / 8, 1 - 0.025 / 8])
    check(
        np.allclose(
            expected, [r.lo95, r.hi95, r.lo_family, r.hi_family], rtol=0, atol=1e-8
        ),
        "Bornes bootstrap differentes",
    )


def audit_result(out):
    stats = read(out / "bilan.json")
    m, first, late = (frame(out / f) for f in FILES)
    for df, (key, _, n) in zip((m, first, late), FILES.values()):
        check(
            len(df) == n and not df.duplicated(key).any(), "Couverture ou identifiants"
        )
        check(
            np.isfinite(df[["bid", "ask", "Dupire_v2"]].values).all(), "Prix non fini"
        )
    check(
        m.groupby("case").size().to_dict() == dict(distributed=32674, sparse=38300),
        "Effectifs mensuels",
    )
    for name, g in [("papier", first), ("temporel", late)]:
        err = float(np.max(np.abs(g.Regime_original - g.ref_archive)))
        near(err, stats["drift_original"][name], "Ecart de rejeu")
        check(err <= TOL, "Ecart de prix du modele original sur " + name)
    books = frame(out / "carnets.csv")
    keys = ["case", "date", "days"]
    b = books.set_index(keys, verify_integrity=True)
    ix = m.groupby(keys, sort=False).indices
    check(len(b) == 1312 and set(b.index) == set(ix), "Identifiants de carnets")
    with gzip.open(out / "ajustements.json.gz", "rt", encoding="utf8") as stream:
        data = json.load(stream)
    check(len(data) == 2624, "Nombre d ajustements")
    preds = m[
        ["Regime_original", "Regime_disponible", "Regime_parite", "Regime_complet"]
    ].to_numpy()
    labels = m.route.to_numpy()
    for k, idx in tqdm(
        ix.items(), unit="carnet", desc="Controle des paires", dynamic_ncols=True
    ):
        r = b.loc[k]
        name = "_".join(map(str, k))
        obs, p = data["obs_" + name], data["par_" + name]
        available = obs["status"] == "ok"
        strict = available and r.missing == 0
        route = (
            "original" if strict else ("paires_disponibles" if available else "parite")
        )
        check(
            r.route == route
            and (labels[idx] == route).all()
            and len(idx) == r.n
            and r.pairs + r.missing == r.visible,
            "Provenance incorrecte",
        )
        check(
            p["status"] == "ok" and obs["status"] == r.observed_status,
            "Statut du solveur",
        )
        expected = [
            obs.get("pts") if strict else None,
            obs.get("pts") if available else None,
            p["pts"],
            (obs if available else p)["pts"],
        ]
        for col, ref in enumerate(expected):
            actual = preds[idx, col]
            check(
                np.isnan(actual).all() if ref is None else np.array_equal(actual, ref),
                "Prix substitue " + name,
            )
        for item, n in [(p, r.visible), (obs, r.pairs)]:
            if item["status"] == "ok":
                choices = [
                    (v["mean_loss"], v["strength"])
                    for v in item["cv"]
                    if v["folds"] == n
                ]
                check(
                    bool(choices) and min(choices)[1] == item["strength"],
                    "Choix de regime incorrect",
                )
                check(
                    abs(item["normalized_mean"] - 1) <= 1e-9
                    and item["max_outside_points"] <= 2e-4,
                    "Loi hors tolerance",
                )
    check(
        (books.route == "original").sum() == stats["strict"]
        and (books.route != "parite").sum() == stats["available"],
        "Couverture",
    )
    scores = frame(out / "scores.csv")
    check(
        len(scores) == 18 and not scores.duplicated(["case", "ref"]).any(),
        "Tableau de scores",
    )
    for row in scores.itertuples(index=False):
        if row.case in ("distributed", "sparse"):
            g = m[m.case == row.case]
        elif row.case == "later":
            g = late
        elif row.case.startswith("later_"):
            g = late[late.date.str.startswith(row.case[6:])]
        else:
            g = first[first.protocol == row.case]
        check(len(g) == row.population, "Population")
        g = g[g[row.ref].notna()]
        check(len(g) == row.n and len(g) > 0, "Denominateur incoherent")
        for tag, model in [("ref", row.ref), ("v2", "Dupire_v2")]:
            err = g[model].to_numpy() - (g.bid.to_numpy() + g.ask.to_numpy()) * 0.5
            near(
                np.linalg.norm(err) / np.sqrt(len(g)),
                getattr(row, "rmse_" + tag),
                "Ecart RMSE",
            )
            near(np.abs(err).mean(), getattr(row, "mae_" + tag), "Ecart MAE")
        near(
            100 * (row.rmse_ref - row.rmse_v2) / row.rmse_ref,
            row.gain_pct,
            "Ecart de gain",
        )
    bounds = frame(out / "bornes.csv")
    check(len(bounds) == 4, "Bornes")
    for r in bounds.itertuples(index=False):
        g = m[m.case == r.case]
        delta = g[r.ref] - (g.ask + g.bid) / 2
        near(
            np.linalg.norm(delta.dropna().to_numpy()) / np.sqrt(len(g)),
            r.rmse_ref_floor,
            "Borne incorrecte",
        )
        check(
            r.missing == delta.isna().sum() and r.observed == delta.count(),
            "Effectifs de borne",
        )
    intervals = frame(out / "intervalles.csv")
    check(
        len(intervals) == 24
        and not intervals.duplicated(["case", "ref", "block"]).any(),
        "Intervalles manquants",
    )
    for r in intervals.itertuples(index=False):
        block_check(m, r)
        point = scores[(scores.case == r.case) & (scores.ref == r.ref)].iloc[0]
        near(r.gain_pct, point.gain_pct, "Estimation ponctuelle")
        check(
            r.n == point.n
            and r.block in (10, 20, 40)
            and r.reps == 12000
            and r.lo_family <= r.lo95 <= r.hi95 <= r.hi_family,
            "Intervalle invalide",
        )
    print(
        f"PASS | {len(m)} prix mensuels | {len(first)} prix du papier | {len(late)} prix temporels | {len(scores)} comparaisons | 24 intervalles",
        flush=True,
    )


def verify(out):
    if (out / "bilan.json").exists():
        audit_result(out)
        return 0
    if (out / "horloge.json").exists():
        h = read(out / "horloge.json")
        inspect_trial(out, h["device"], h["workers"], h["gpu_id"])
        audit_result(out / "comparaison")
        return 0
    config = read(out / "session.json")
    progress = read(out / "status.json")
    check(progress["state"] == "complete", "Session non validee")
    table = frame(out / "temps.csv")
    check(len(table) == progress["total"], "Passages manquants")
    last = {}
    pairs = {}
    for rec in table.itertuples(index=False):
        folder = out / rec.folder
        check(
            folder.parent == out and seal(folder) == read(folder / "validated.json"),
            "Pieces modifiees",
        )
        a, _ = inspect_trial(folder, rec.device, config["workers"], config["gpu_id"])
        near(a["wall_s"], rec.wall_s, "Ecart de temps")
        audit_result(folder / "comparaison")
        if rec.device in last:
            check(
                all(z["outside"] == 0 for z in compare_files(last[rec.device], folder)),
                "Repetitions differentes",
            )
        last.setdefault(rec.device, folder)
        pairs.setdefault(rec.pair, {})[rec.device] = folder
    if config["devices"] == "both":
        for d in pairs.values():
            check(
                all(z["outside"] == 0 for z in compare_files(d["cpu"], d["cuda"])),
                "Echec CPU/CUDA",
            )
        measured = speed(table.to_dict("records"))
        saved = frame(out / "acceleration.csv")
        check(
            list(saved.metric) == list(measured.metric)
            and np.allclose(
                saved.paired_speedup_median,
                measured.paired_speedup_median,
                atol=1e-10,
                rtol=0,
            ),
            "Rapports incorrects",
        )
        near(
            read(out / "resultat.json")["speedup"],
            measured.iloc[0].paired_speedup_median,
            "Rapport incorrect",
        )
    print("PASS | temps et controles des passages")
    return 0
