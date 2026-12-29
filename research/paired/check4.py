"""Independent audit from the raw contract rows, the frozen masks and the exports."""

import gzip
import json
from tqdm import tqdm
import episodes4
from routes4 import lift_marks
import regimes
from origin import terminal

from base4 import (
    np,
    pd,
    require,
    sha,
    read,
    KEY,
    IX,
    fingerprint,
    panels,
    STRENGTHS,
    original_pairs,
    training_curve,
    distance,
)


def take(path):
    return pd.read_csv(path, float_precision="round_trip")


def intervals(raw, L):
    n = len(raw)
    rng = np.random.default_rng(7761918)
    values = []
    for _ in range(120):
        idx = rng.integers(0, n, (100, (n + L - 1) // L))
        idx = ((idx[:, :, None] + np.arange(L)) % n).reshape(100, -1)[:, :n]
        s = raw[idx].sum(axis=1)
        values.extend(100 * (1 - np.sqrt(s[:, 0] / s[:, 1])))
    return np.quantile(
        values, [0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4, 0.025 / 12, 1 - 0.025 / 12]
    )


def evaluate(z, r, quotes, D, F):
    # Reconstruct the original law with its selected strength (no new model selection).
    k, cp = z.target()
    sel = r["idx"]
    if r["start"] != z.date:
        val, diag = lift_marks(
            quotes, r, k[sel], cp[sel], r["path"], r["start"], z.expiry
        )
        require(
            np.max(abs(np.subtract(diag["posterior"], r["posterior"]))) < 1e-7,
            "Poids du filtre non reproduits",
        )
        return val
    fn = terminal.entropy_projection
    try:
        if r.get("retry"):
            terminal.entropy_projection = regimes.hat_entropy
        law = terminal.fit_terminal(quotes, D, F, r["strength"])
    finally:
        terminal.entropy_projection = fn
    val = law.prices(k[sel])
    return np.where(cp[sel] > 0, val[:, 0], val[:, 1])


def verify(out, source, hashes=True, bootstrap=True, reprice=True, quiet=False):
    if hashes:
        for name, h in read(out / "empreintes.json").items():
            require(sha(out / name) == h, "Fichier modifié " + name)
    spec = read(out / "session.json")
    require(
        source.digest == spec["source"] and fingerprint() == spec["software"]["engine"],
        "Source ou moteur différent",
    )
    extras = episodes4.audit(
        {q: take(out / (q + ".csv")) for q in ["papier", "temporel"]}, source
    )
    saved = take(out / "autres_tests.csv")
    pd.testing.assert_frame_equal(
        extras, saved, check_exact=False, rtol=1e-10, atol=1e-10
    )
    df, plans, truth = panels()
    ref = source.reference(truth).set_index(IX)
    m = take(out / "prix.csv.gz").set_index(IX, verify_integrity=True)
    require(len(m) == len(ref) and ref.index.isin(m.index).all(), "Clés différentes")
    m = m.loc[ref.index]
    for c, t in [
        ("bid", "bid"),
        ("ask", "ask"),
        ("f", "f"),
        ("d", "d"),
        ("Dupire_b3", "Dupire_v2"),
        ("Regime_strict_b3", "Regime_original"),
        ("Regime_disponible_b3", "Regime_disponible"),
    ]:
        require(
            np.array_equal(m[c], ref[t], equal_nan=True),
            "Champ JCF 3 non conservé " + t,
        )
    known = m.Regime_disponible_b3.notna()
    require(
        np.array_equal(
            m.Regime_continuite, m.Regime_disponible_b3.fillna(m.Regime_recalibre)
        ),
        "Continuité invalide",
    )
    require(
        np.array_equal(m.route.isin(["strict", "visible"]), known)
        and np.array_equal(m.route.eq("strict"), m.Regime_strict_b3.notna()),
        "Statut strict ou visible",
    )
    require(
        np.isfinite(
            m[
                [
                    "Dupire_b3",
                    "Dupire_commun",
                    "Regime_recalibre",
                    "Regime_continuite",
                    "Dupire_maillage_grossier",
                ]
            ]
        )
        .all()
        .all(),
        "Prix manquants",
    )
    m = m.reset_index()
    raw = df[df.date >= 20240101]
    legs = {
        (d, e, k, c): (b, a)
        for d, e, k, c, b, a in raw[
            ["date", "expiry", "K", "cp", "bid", "ask"]
        ].itertuples(index=False, name=None)
    }
    future = {
        (d, e): (b + a) / 2
        for d, e, b, a in raw[["date", "expiry", "fb", "fa"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    }
    dates = raw.groupby("expiry").date.unique().to_dict()
    keys = {}
    for d, e, k, c in legs:
        if c == 1 and (d, e, k, -1) in legs:
            keys.setdefault((d, e), set()).add(k)
    counts = take(out / "carnets.csv").set_index(KEY, verify_integrity=True)
    pairs = take(out / "paires.csv")
    segments = pairs.groupby(KEY + ["segment"]).indices
    require(
        not pairs.duplicated(KEY + ["segment", "k"]).any(), "Paire utilisée deux fois"
    )
    fitted = json.loads(gzip.decompress((out / "ajustements.json.gz").read_bytes()))
    require(len(counts) == len(fitted) == len(plans), "Nombre de carnets incorrect")
    ix = m.groupby(KEY, sort=False).indices
    nseg = 0
    nlegs = 0
    under = 0
    nrepriced = 0
    maxerr = 0.0
    calibrations = take(out / "calibrations.csv").set_index(
        KEY + ["segment"], verify_integrity=True
    )
    for key, z in tqdm(
        plans.items(), desc="Contrôle indépendant", unit="carnet", disable=quiet
    ):
        g = m.iloc[ix[key]]
        row = counts.loc[key]
        today = keys.get((z.date, z.expiry), set()) - set(z.k)
        under += int(len(today) < 3)
        require(
            row.eligible_today == len(today)
            and row.on_mask == len(today & set(z.visible))
            and len(g) == row.n
            and set(g.route) == {row.route},
            "Disponibilité ou route " + z.tag,
        )
        require(
            row.max_age == g.age.max() and row.segments == len(fitted[z.tag]["parts"]),
            "Résumé par carnet",
        )
        require(
            (len(today) < 3) == bool(row.max_age > 0),
            "Calibrations du jour non maximales",
        )
        used = []
        for i, r in enumerate(fitted[z.tag]["parts"]):
            nseg += 1
            s = pairs.iloc[segments[(*key, i)]]
            day = r["start"]
            age = distance(z.date, day)
            require(
                len(r["strikes"]) == len(s)
                and 3 <= len(s) <= len(z.visible)
                and s.k.tolist() == r["strikes"],
                "Budget de paires",
            )
            held = g.iloc[r["idx"]]
            used.extend(r["idx"])
            require(
                day <= z.date
                and 0 <= age <= 31
                and not set(held.k).intersection(s.k)
                and set(held.segment) == {i},
                "Fuite de strike ou de date " + z.tag,
            )
            require(
                set(held.source_date) == {day}
                and set(held.age) == {age}
                and set(s.expiry) == {z.expiry}
                and set(s.source_date) == {day},
                "Mauvaise horloge",
            )
            source_fold = plans.get((z.case, day, distance(z.expiry, day)))
            require(
                source_fold is None or not set(s.k).intersection(source_fold.k),
                "Cotations masquées à la date source",
            )
            require(
                set(s.route) == {r["route"]} and r["route"] == row.route,
                "Type incohérent",
            )
            if row.route == "strict":
                require(set(s.k) == set(z.visible), "Paires strictes")
            elif row.route == "visible":
                require(set(s.k) == today.intersection(z.visible), "Paires visibles")
            elif row.route == "subset":
                require(set(s.k) < set(z.visible), "Sous-ensemble attendu")
            elif row.route == "expanded":
                require(
                    set(s.k) <= today and bool(set(s.k) - set(z.visible)),
                    "Extension du jour",
                )
            else:
                require(
                    row.route in ("temporal", "temporal_split") and age > 0,
                    "Origine inconnue",
                )
            require(
                (age > 0) == row.route.startswith("temporal"), "Horloge incohérente"
            )
            store = {}
            for j, a in enumerate(s.itertuples()):
                cols = (a.call_bid, a.call_ask, a.put_bid, a.put_ask)
                require(
                    cols
                    == tuple(r["legs"][j])
                    == legs[(day, z.expiry, a.k, 1)] + legs[(day, z.expiry, a.k, -1)],
                    "Jambe non observée",
                )
                store[a.k] = cols
                nlegs += 2
            quotes = original_pairs(store, r["strikes"])
            _, D, F = training_curve(quotes)
            ctrl = calibrations.loc[(*key, i)]
            require(
                ctrl.pairs == len(s) == ctrl.iv_points
                and ctrl.d == r["d"]
                and ctrl.f == r["f"]
                and ctrl.n == len(held),
                "Paires et portage communs",
            )
            require(
                abs(
                    ctrl.grid_error
                    - (held.Dupire_commun - held.Dupire_maillage_grossier).abs().max()
                )
                < 1e-8,
                "Maillage de contrôle",
            )
            if reprice:
                vals = evaluate(z, r, quotes, D, F)
                err = np.max(np.abs(vals - held.Regime_recalibre.to_numpy()))
                require(err < 1e-5, "Écart de revalorisation " + z.tag + " " + str(err))
                nrepriced += len(vals)
                maxerr = max(float(err), maxerr)

            require(
                abs(r["d"] - D) < 1e-12 and abs(r["f"] - F) < 1e-7, "Portage différent"
            )
            require(
                r["min_midpoint_adjustment"] <= 1 + 1e-5
                and abs(r["normalized_mean"] - 1) < 1e-9
                and r["max_outside_points"] <= 2e-4,
                "Loi non conforme",
            )
            valid = [v for v in r["cv"] if v["folds"] == len(s)]
            require(
                tuple(v["strength"] for v in r["cv"]) == STRENGTHS
                and min(valid, key=lambda v: (v["mean_loss"], v["strength"]))[
                    "strength"
                ]
                == r["strength"],
                "Sélection originale",
            )
            require(np.array_equal(held.Regime_recalibre, r["pts"]), "Prix incohérent")
            if age:
                track = [
                    [int(d), future[(d, z.expiry)]]
                    for d in sorted(dates[z.expiry])
                    if day < d <= z.date
                ]
                u = 96 * age / (96 * distance(z.expiry, day) - 1)
                require(
                    r["path"] == track
                    and r["forecast_f"] == z.f
                    and abs(r["forecast_d"] - D ** (1 - u)) < 1e-10
                    and abs(sum(r["posterior"]) - 1) < 1e-9,
                    "Filtrage causal",
                )
        require(sorted(used) == list(range(len(g))), "Cible omise ou dupliquée")
    require(nlegs == 2 * len(pairs) and nseg == len(segments), "Segments superflus")
    scores = take(out / "scores.csv")
    groups = {}
    for r in scores.itertuples():
        g = m[m.case == r.case]
        if r.scope == "today":
            g = g[g.age == 0]
        elif r.scope == "prior":
            g = g[g.age > 0]
        elif r.scope == "strict":
            g = g[g.route == "strict"]
        elif r.scope == "available_JCF3":
            g = g[g.Regime_disponible_b3.notna()]
        elif r.scope == "extended_only":
            g = g[g.Regime_disponible_b3.isna()]
        elif r.scope.startswith("route_"):
            g = g[g.route == r.scope[6:]]
        else:
            require(r.scope == "full", "Population inconnue")
        target = 0.5 * (g.bid + g.ask)
        err = g[[r.dupire, r.reference]].sub(target, axis=0).pow(2)
        a, b = np.sqrt(err.sum(axis=0).to_numpy() / len(g))
        require(
            len(g) == r.n
            and max(
                abs(a - r.rmse_v2),
                abs(b - r.rmse_ref),
                abs(100 * (1 - a / b) - r.gain_pct),
            )
            < 1e-8,
            "Score non reproduit",
        )
        if r.scope in ("full", "today", "strict"):
            groups[(r.scope, r.case, r.design)] = err.groupby(g.date).sum().to_numpy()
    ci = take(out / "intervalles.csv")
    require(
        len(ci) == 36
        and len(groups) == 18
        and not ci.duplicated(["scope", "case", "design", "block"]).any(),
        "Tableau incomplet",
    )
    if bootstrap:
        for r in ci.itertuples():
            q = intervals(groups[(r.scope, r.case, r.design)], r.block)
            require(
                np.max(
                    abs(
                        q
                        - [
                            r.lo95,
                            r.hi95,
                            r.lo_bonf4,
                            r.hi_bonf4,
                            r.lo_bonf12,
                            r.hi_bonf12,
                        ]
                    )
                )
                < 1e-7,
                "IC non reproduit",
            )
    return dict(
        coverage="PASS",
        regime_repriced=nrepriced,
        max_repricing_error=maxerr if reprice else None,
        paper_targets=int(extras.loc[extras.source == "papier", "n"].sum()),
        later_targets=int(extras.loc[extras.source == "temporel", "n"].sum()),
        max_episode_gap=float(extras.max_ref_gap.max()),
        unique_monthly_quotes=len(m.drop_duplicates(IX[1:])),
        same_day_maximum_reached=bool(
            len(plans) - under == (counts.max_age == 0).sum()
        ),
        strict_complete=bool((counts.route == "strict").all()),
        books=len(plans),
        strict_books=int((counts.route == "strict").sum()),
        max_same_day_books=len(plans) - under,
        same_day_books=int((counts.max_age == 0).sum()),
        temporal_books=int((counts.max_age > 0).sum()),
        prices=len(m),
        temporal_prices=int((m.age > 0).sum()),
        same_day_prices=int((m.age == 0).sum()),
        legs_checked=nlegs,
        segments=nseg,
        max_age_days=int(m.age.max()),
        fixed_prices_preserved=int(known.sum()),
        max_strict_recalibration_gap=float(
            m.loc[m.route == "strict", "ecart_recalibration"].max()
        ),
        drift_books_over_tolerance=len(
            m[m.ecart_recalibration > 1e-5].drop_duplicates(KEY)
        ),
        independent_intervals=len(ci) if bootstrap else 0,
        score_rows=len(scores),
    )
