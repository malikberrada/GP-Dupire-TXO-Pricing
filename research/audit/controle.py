"""Contrôle indépendant des prix mensuels de JCF 4, sans réestimation ni écriture dans les sources."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from tqdm import tqdm

KEY = ["case", "date", "days"]
IX = KEY + ["k", "cp"]
SEG = KEY + ["segment"]
TOL = 1e-10
BLOCKS = (10, 20, 40)
SEED = 7761918


def check(test, msg):
    if not test:
        raise ValueError(msg)


class Source:
    def __init__(self, name, marker):
        path = Path(name)
        self.archive = ZipFile(path) if path.is_file() else None
        if self.archive:
            matches = [
                x
                for x in self.archive.namelist()
                if x == marker or x.endswith("/" + marker)
            ]
            check(len(matches) == 1, "Marqueur non unique " + marker)
            self.root = matches[0][: -len(marker)]
        else:
            self.root = path

    def get(self, name):
        return (
            self.archive.read(self.root + name)
            if self.archive
            else (self.root / name).read_bytes()
        )

    def csv(self, name):
        return pd.read_csv(
            io.BytesIO(self.get(name)),
            compression="gzip" if name.endswith(".gz") else None,
            float_precision="round_trip",
        )


def measure(x, y):
    a, b = np.sqrt(np.mean(x * x)), np.sqrt(np.mean(y * y))
    return a, b, 100 * (1 - a / b)


def boot(loss, block, family):
    # Dates admissibles groupées, jamais de tirage indépendant par strike.
    random = np.random.default_rng(SEED)
    n = len(loss)
    samples = []
    for _ in range(120):
        starts = random.integers(0, n, size=(100, (n + block - 1) // block))
        indices = ((starts[:, :, None] + np.arange(block)) % n).reshape(100, -1)[:, :n]
        sums = loss[indices].sum(axis=1)
        samples.extend(100 * (1 - np.sqrt(sums[:, 0] / sums[:, 1])))
    return np.quantile(samples, [0.025, 0.975, 0.025 / family, 1 - 0.025 / family])


def check_scores(df, source):
    original = source.csv("intervalles.csv")
    scores = source.csv("scores.csv")
    rows = []
    for q in tqdm(original.itertuples(), total=len(original), desc="Intervalles JCF 4"):
        g = df[df.case == q.case]
        if q.scope == "strict":
            g = g[g.route == "strict"]
        elif q.scope == "today":
            g = g[g.age == 0]
        else:
            check(q.scope == "full", "Population inconnue")
        if q.design == "matched":
            a, b = "Dupire_commun", "Regime_recalibre"
        else:
            check(q.design == "fixed", "Comparaison inconnue")
            a, b = "Dupire_b3", "Regime_continuite"
        err = g[[a, b]].sub((g.bid + g.ask) / 2, axis=0)
        x, y, gain = measure(err[a], err[b])
        ref = scores[
            (scores["case"] == q.case)
            & (scores.scope == q.scope)
            & (scores.design == q.design)
        ]
        check(len(ref) == 1 and ref.n.iloc[0] == len(g), "Effectifs")
        check(
            np.max(
                np.abs(
                    np.array([x, y, gain])
                    - ref[["rmse_v2", "rmse_ref", "gain_pct"]].iloc[0].values
                )
            )
            < 1.0e-8,
            "Scores",
        )
        losses = err.pow(2).groupby(g.date, sort=True).sum().to_numpy()
        ci = boot(losses, q.block, 12)
        check(
            np.max(np.abs(ci - [q.lo95, q.hi95, q.lo_bonf12, q.hi_bonf12])) < 1e-7,
            "Intervalle",
        )
        rows.append(
            dict(
                scope=q.scope,
                case=q.case,
                design=q.design,
                n=len(g),
                block=q.block,
                rmse_dupire=x,
                rmse_ref=y,
                gain_pct=gain,
                lo95=ci[0],
                hi95=ci[1],
                lo_bonf12=ci[2],
                hi_bonf12=ci[3],
            )
        )
    check(len(rows) == 36, "36 contrôles attendus")
    return pd.DataFrame(rows)


def calendar(p, cal):
    # Sur les cas décalés, le portage correspond au jour de revalorisation.
    cal = cal.copy()
    cal["F"] = cal.reval_f.fillna(cal.f)
    cal["D"] = cal.reval_d.fillna(cal.d)
    t = p.merge(cal[SEG + ["D", "F"]], how="left", on=SEG, validate="m:1")
    check((t.D > 0).all() and (t.F > 0).all(), "Portage invalide")
    pairs = []
    details = []
    vertical = []
    for model in ["Dupire_b3", "Dupire_commun", "Regime_recalibre"]:
        m = t.copy()
        if model == "Dupire_b3":
            m["D"] = m.d
            m["F"] = m.f
        m["x"] = m.k / m.F
        m["value"] = m[model] / (m.F * m.D) + np.where(m.cp < 0, 1 - m.x, 0.0)
        m = m.sort_values(KEY + ["x"])
        prev = {}
        for (case, date, days), s in tqdm(
            m.groupby(KEY, sort=False), desc=model, unit="carnet"
        ):
            group = (case, date)
            same = s.D.nunique() == 1 and s.F.nunique() == 1
            x = s.x.to_numpy()
            val = s.value.to_numpy()
            route = s.route.iloc[0]
            if same:
                check((np.diff(x) > 0).all(), "Doublon de strike")
                slopes = np.diff(val) / np.diff(x)
                dd = np.diff(slopes)
                vertical.append(
                    dict(
                        model=model,
                        case=case,
                        date=date,
                        days=days,
                        n=len(dd),
                        bad=int(sum(dd < -TOL)),
                        worst=float(dd.min()),
                    )
                )
            if group in prev:
                prior_days, r0, ok0, u, v = prev[group]
                row = dict(
                    model=model,
                    case=case,
                    date=date,
                    near_days=prior_days,
                    far_days=days,
                    near_route=r0,
                    far_route=route,
                    strict_both=(r0 == route == "strict"),
                )
                inside = (u >= x[0]) & (u <= x[-1])
                if not same or not ok0 or not inside.any():
                    pairs.append(
                        dict(
                            **row,
                            status="portage_multiple"
                            if not (same and ok0)
                            else "sans_intersection",
                            tests=0,
                            violations=0,
                            max_gap=np.nan,
                        )
                    )
                else:
                    h = u[inside]
                    near = v[inside]
                    j = np.clip(np.searchsorted(x, h), 1, len(x) - 1)
                    alpha = (h - x[j - 1]) / (x[j] - x[j - 1])
                    chord = (1 - alpha) * val[j - 1] + alpha * val[j]
                    check(
                        np.max(np.abs(np.interp(h, x, val) - chord)) < 1.0e-12, "Corde"
                    )
                    gap = near - chord
                    ids = np.flatnonzero(gap > TOL)
                    pairs.append(
                        dict(
                            **row,
                            status="tested",
                            tests=len(gap),
                            violations=len(ids),
                            max_gap=gap.max(),
                        )
                    )
                    for i in ids:
                        l = j[i] - 1
                        details.append(
                            dict(
                                **row,
                                x=h[i],
                                c_near=near[i],
                                x_left=x[l],
                                x_right=x[l + 1],
                                c_left=val[l],
                                c_right=val[l + 1],
                                alpha=alpha[i],
                                chord=chord[i],
                                gap=gap[i],
                            )
                        )
            prev[group] = (days, route, same, x, val)
    return pd.DataFrame(pairs), pd.DataFrame(details), pd.DataFrame(vertical)


def other(p, source):
    old = source.csv("etude/monthly.csv.gz").set_index(IX, verify_integrity=True)
    base = p.set_index(IX, verify_integrity=True)
    check(len(old) == len(base) and base.index.isin(old.index).all(), "Clés JCF 1")
    old = old.loc[base.index]
    check(
        np.max(
            np.abs(
                old[["bid", "ask", "f", "d"]].to_numpy()
                - base[["bid", "ask", "f", "d"]].to_numpy()
            )
        )
        < 1.0e-10,
        "Cibles incompatibles",
    )
    df = base.join(old[["eSSVI", "SANOS"]]).reset_index()
    check(np.isfinite(df[["eSSVI", "SANOS"]].to_numpy()).all(), "Prix manquants")
    rows = []
    for label, g in df.groupby("case"):
        for model in ["eSSVI", "SANOS"]:
            err = g[["Dupire_b3", model]].sub((g.bid + g.ask) / 2, axis=0)
            a, b, gain = measure(err.Dupire_b3, err[model])
            losses = err.pow(2).groupby(g.date, sort=True).sum().to_numpy()
            for length in BLOCKS:
                l, h, f1, f2 = boot(losses, length, 4)
                rows.append(
                    dict(
                        case=label,
                        model=model,
                        n=len(g),
                        block=length,
                        rmse_v2=a,
                        rmse_reference=b,
                        gain_pct=gain,
                        lo95=l,
                        hi95=h,
                        lo_bonf4=f1,
                        hi_bonf4=f2,
                    )
                )
    return pd.DataFrame(rows)


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("j4", type=Path)
    cmd.add_argument("--jcf1", type=Path)
    cmd.add_argument("--out", type=Path, default=Path("controle_j4"))
    args = cmd.parse_args()
    source = Source(args.j4, "empreintes.json")
    digests = json.loads(source.get("empreintes.json"))
    for f, h in digests.items():
        check(
            Path(f).name == f
            and f not in (".", "..")
            and hashlib.sha256(source.get(f)).hexdigest() == h,
            "Empreinte " + f,
        )
    p = source.csv("prix.csv.gz")
    check(len(p) == 70974 and not p.duplicated(IX).any(), "Échantillon mensuel")
    check(
        np.isfinite(
            p[
                ["Dupire_b3", "Dupire_commun", "Regime_recalibre", "Regime_continuite"]
            ].to_numpy()
        ).all(),
        "Prix manquants",
    )
    results = {"scores_controles": check_scores(p, source)}
    pairs, detail, vertical = calendar(p, source.csv("calibrations.csv"))
    results.update(paires=pairs, ecarts=detail, convexite=vertical)
    g = pairs[pairs.status == "tested"]
    recap = g.groupby(["model", "case"], as_index=False).agg(
        pairs=("tests", "size"),
        points=("tests", "sum"),
        pairs_with_gap=("violations", lambda a: (a > 0).sum()),
        points_with_gap=("violations", "sum"),
        max_gap=("max_gap", "max"),
    )
    results["bilan"] = recap
    print(recap.to_string(index=False))
    if args.jcf1:
        results["comparateurs"] = other(p, Source(args.jcf1, "etude/monthly.csv.gz"))
        print(
            results["comparateurs"].query("block==20").round(4).to_string(index=False)
        )
    args.out.mkdir(parents=True, exist_ok=False)
    for name, q in results.items():
        q.to_csv(args.out / (name + ".csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
