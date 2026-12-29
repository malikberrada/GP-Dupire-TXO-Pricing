"""Strike convexity at hidden quotes plus a full support check of the exported laws."""

import pandas as pd
import numpy as np
from tqdm import tqdm
from common import read, sha, CASES

TOL = 1.0e-10
CUTS = (0.0, 1.0e-12, TOL, 1.0e-8, 1.0e-6)


def calls(df, model):
    # Both ITM and OTM puts are converted via C = P + D(F-K).
    return df[model].to_numpy() + np.where(df.cp < 0, df.d * (df.f - df.k), 0.0)


def slopes(k, c):
    dx = np.diff(k)
    if not (dx > 0).all():
        raise ValueError("Strikes must be distinct and increasing")
    s = np.diff(c) / dx
    # A separate chord formula for the same butterfly price.
    over = c[1:-1] - (dx[1:] * c[:-2] + dx[:-1] * c[2:]) / (dx[1:] + dx[:-1])
    scale = dx[1:] * dx[:-1] / (dx[1:] + dx[:-1])
    if not np.allclose(-np.diff(s) * scale, over, rtol=1.0e-9, atol=2.0e-10):
        raise ArithmeticError("Chord cross-check failed")
    return s, over, scale


def check_table(df, models, full=True):
    if not set(df.case).issubset(CASES):
        raise ValueError("Unexpected monthly mask")
    if full:
        if df.groupby("case").size().to_dict() != {
            "distributed": 32674,
            "sparse": 38300,
        }:
            raise ValueError("Incomplete monthly file")
        if df.groupby(["case", "date", "days"]).ngroups != 1312:
            raise ValueError("Invalid dates or tenors")
    if df.duplicated(["case", "date", "days", "k"]).any():
        raise ValueError("Duplicate strike")
    if not np.isfinite(
        df[["date", "days", "k", "f", "d", "cp", "bid", "ask", *models]].values
    ).all():
        raise ValueError("Invalid numbers")
    if (
        (df["ask"] < df["bid"]).any()
        or (df[["f", "k", "d", "days"]] <= 0).any().any()
        or not df.cp.isin([-1, 1]).all()
    ):
        raise ValueError("Invalid data")


def convex(df, models=("GP_raw", "Dupire"), quiet=False, full=True):
    check_table(df, models, full)
    rows = []
    details = []
    sensitivity = []
    for case, m in df.groupby("case", sort=False):
        m = m.sort_values(["date", "days", "k"])
        vals = {name: calls(m, name) for name in models}
        y = (m.bid.to_numpy() + m.ask.to_numpy()) * 0.5
        stats = {name: [] for name in models}
        hits = {name: set() for name in models}
        ix = m.groupby(["date", "days"], sort=False).indices
        strikes = m.k.to_numpy()
        dfw = m[["d", "f"]].to_numpy()
        for (day, days), ids in tqdm(
            ix.items(),
            total=len(ix),
            desc="Convexite " + case,
            unit="carnet",
            disable=quiet,
            dynamic_ncols=True,
        ):
            if np.ptp(dfw[ids], axis=0).max() > 1e-12:
                raise ValueError("Inconsistent carry")
            k = strikes[ids]
            for name in models:
                c = vals[name][ids]
                s, gap, w = slopes(k, c)
                ds = np.diff(s)
                stats[name].append(ds)
                bad = ds < -TOL
                if not np.array_equal(bad, gap > TOL * w):
                    raise ArithmeticError("Disagreement between slope and chord")
                if bad.any():
                    hits[name].add((day, days))
                for i in np.flatnonzero(bad):
                    details.append(
                        [
                            case,
                            name,
                            day,
                            days,
                            *k[i : i + 3],
                            *c[i : i + 3],
                            s[i],
                            s[i + 1],
                            ds[i],
                            gap[i],
                        ]
                    )
        for name in models:
            ds = np.concatenate(stats[name])
            for tol in CUTS:
                sensitivity.append(
                    dict(
                        case=case,
                        model=name,
                        slope_tol=tol,
                        violations=int((ds < -tol).sum()),
                    )
                )
            rows.append(
                dict(
                    case=case,
                    model=name,
                    books=len(ix),
                    triples=len(ds),
                    violations=int((ds < -TOL).sum()),
                    books_affected=len(hits[name]),
                    dates_affected=len(set(q[0] for q in hits[name])),
                    min_delta_slope=float(np.min(ds)),
                    slope_tol=TOL,
                    n=len(m),
                    rmse=np.sqrt(np.mean((m[name].values - y) ** 2)),
                )
            )
    columns = [
        "case",
        "model",
        "date",
        "days",
        "k_left",
        "k_mid",
        "k_right",
        "c_left",
        "c_mid",
        "c_right",
        "left_slope",
        "right_slope",
        "delta_slope",
        "excess_points",
    ]
    return (
        pd.DataFrame(rows),
        pd.DataFrame(details, columns=columns),
        pd.DataFrame(sensitivity),
    )


def verify_laws(laws, df, quiet=False):
    rows = []
    keys = set()
    for name, z in laws.items():
        src, case, day, days, digest = name.split("/")
        if src != "monthly":
            continue
        k = (case, int(day), int(days))
        if k in keys or round(z["t"] * 365) != k[2]:
            raise ValueError("Invalid key")
        keys.add(k)
        rows.append((k, z))
    table = df.groupby(["case", "date", "days"], sort=False).indices
    if keys != set(table):
        raise ValueError("Incomplete monthly laws")
    out = []
    prev = None
    from sanos import kernel

    for (case, day, n), s in tqdm(
        sorted(rows),
        desc="Lois et calendriers",
        unit="echeance",
        disable=quiet,
        dynamic_ncols=True,
    ):
        a, p = np.array(s["a"]), np.array(s["p"])
        if not (
            np.isfinite(np.r_[p, a, s["h"]]).all()
            and a.min() > 0
            and (np.diff(a) > 0).all()
            and p.min() >= 0
            and s["h"] > 0
        ):
            raise ValueError("Invalid law")
        k = (case, day, n)
        group = df.iloc[table[k]]
        if max(abs(group.f - s["f"]).max(), abs(group.d - s["d"]).max()) > 1.0e-10:
            raise ValueError("Forward or discount mismatch")
        x = group.k.values / s["f"]
        pt = (
            (kernel(x, a, s["h"]) @ p + np.maximum(group.cp.values * (1 - x), 0))
            * s["f"]
            * s["d"]
        )
        gap = max(abs(pt - group.Dupire.to_numpy()))
        if prev is None or prev[0] != k[:2]:
            u = np.array([1.0])
            v = np.array([1.0])
            h = 0.0
        else:
            _, u, v, h = prev
        knots = np.union1d(a, u)
        slack = kernel(knots, a, 0) @ p - kernel(knots, u, 0) @ v
        out.append(
            dict(
                case=case,
                date=day,
                days=n,
                calendar_pair=h > 0,
                knots=len(knots),
                minimum_mass=p.min(),
                mass_err=abs(p.sum() - 1),
                mean_err=abs(p @ a - 1),
                h_increase=s["h"] - h,
                min_gap=float(slack.min()),
                max_repricing=gap,
            )
        )
        if (
            max(abs(p.sum() - 1), abs(p @ a - 1), h - s["h"], -slack.min()) > TOL
            or gap > 1e-5
        ):
            raise ArithmeticError(f"Exported law invalid {k}")
        prev = (k[:2], a, p, s["h"])
    return pd.DataFrame(out)


def tables(raw):
    q = read(raw / "protocol.json")
    if (
        q["mode"] != "full"
        or q["no_ah"]
        or q["version"] != "1.0.0"
        or read(raw / "status.json")["status"] != "complete"
    ):
        raise ValueError("Native full run required")
    from better_dupire.market import DATA

    if q["data"] != sha(DATA / "manifest.json"):
        raise ValueError("Dataset mismatch")
    return tuple(
        pd.read_csv(raw / f, float_precision="round_trip")
        for f in ("monthly_prices.csv.gz", "paper_prices.csv", "later_prices.csv")
    )
