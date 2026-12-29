"""Quote-weighted pricing error and paired circular block bootstrap across eligible dates."""

import numpy as np
import pandas as pd
from tqdm import tqdm
from match import MODELS, check

SEED = 7761918
REPS = 12000
BLOCKS = (10, 20, 40)
FAMILY = len(MODELS) * 2


def metrics(case, g, model, total):
    mid = (g.bid + g.ask) / 2
    row = dict(
        case=case,
        ref=model,
        n=len(g),
        population=total,
        coverage_pct=100 * len(g) / total,
    )
    check(
        len(g) > 0
        and np.isfinite(g[["bid", "ask", "Dupire_v2", model]].to_numpy()).all(),
        "Prix incomplets",
    )
    for label, p in [("v2", g.Dupire_v2), ("ref", g[model])]:
        err = (p - mid).abs()
        outside = np.maximum(0, err - (g.ask - g.bid) / 2)
        for name, stat in [
            ("rmse", np.sqrt((err**2).mean())),
            ("mae", err.mean()),
            ("inside_pct", 100 * (outside <= 1e-5).mean()),
            ("outside", outside.mean()),
        ]:
            row[name + "_" + label] = stat
    row["gain_pct"] = (
        100 * (1 - row["rmse_v2"] / row["rmse_ref"]) if row["rmse_ref"] else np.nan
    )
    return row


def bound(case, g, model):
    # No prediction is imputed. Every missing contribution to SSE is nonnegative.
    target = (g.bid + g.ask) / 2
    ok = g[model].notna()
    a = ((g[model][ok] - target[ok]) ** 2).sum()
    b = ((g.Dupire_v2 - target) ** 2).sum()
    k = int((~ok).sum())
    lower = np.sqrt(a / len(g))
    return dict(
        case=case,
        ref=model,
        total=len(g),
        observed=int(ok.sum()),
        missing=k,
        sse_known=a,
        sse_v2=b,
        rmse_v2_full=np.sqrt(b / len(g)),
        rmse_ref_floor=lower,
        v2_beats_any_completion=bool(a > b),
        min_gain_pct=100 * (1 - np.sqrt(b / a)) if a else np.nan,
        missing_rmse_for_tie=np.sqrt((b - a) / k) if k and a <= b else np.nan,
    )


def intervals(case, g, ref, bar):
    # Each row below contains the two sums of squared errors on the same day.
    errors = g[["Dupire_v2", ref]].sub((g.bid + g.ask) / 2, axis=0).pow(2)
    s = errors.groupby(g.date, sort=True).sum().to_numpy()
    n = len(s)
    check(
        n >= max(BLOCKS) and (s[:, 1] > 0).all(),
        "Jours insuffisants ou denominateur nul",
    )
    for length in BLOCKS:
        rng = np.random.default_rng(SEED)
        gains = []
        for i in range(0, REPS, 100):
            r = min(100, REPS - i)
            start = rng.integers(0, n, (r, (n + length - 1) // length))
            ix = ((start[:, :, None] + np.arange(length)) % n).reshape(r, -1)[:, :n]
            ss = s[ix].sum(axis=1)
            gains.extend(100 * (1 - np.sqrt(ss[:, 0] / ss[:, 1])))
            bar.update(r)
        lo, hi, lf, hf = np.quantile(
            gains, [0.025, 0.975, 0.025 / FAMILY, 1 - 0.025 / FAMILY]
        )
        yield dict(
            case=case,
            ref=ref,
            dates=n,
            n=len(g),
            block=length,
            seed=SEED,
            reps=REPS,
            gain_pct=100 * (1 - np.sqrt(s[:, 0].sum() / s[:, 1].sum())),
            lo95=lo,
            hi95=hi,
            lo_family=lf,
            hi_family=hf,
            family=FAMILY,
        )


def tables(out, m, books, paper, later, quiet):
    reports = []
    bounds = []
    bootstrap = []
    with tqdm(
        total=FAMILY * len(BLOCKS) * REPS,
        desc="Bootstrap des paires de prix",
        unit="tirage",
        disable=quiet,
    ) as bar:
        for case, g in m.groupby("case", sort=True):
            for model in MODELS:
                shared = g.dropna(subset=[model])
                reports.append(metrics(case, shared, model, len(g)))
                if model in MODELS[:2]:
                    bounds.append(bound(case, g, model))
                bootstrap.extend(intervals(case, shared, model, bar))
    for name, g in paper.groupby("protocol", sort=False):
        reports.append(metrics(name, g, "Regime_original", len(g)))
    reports.append(metrics("later", later, "Regime_original", len(later)))
    for month, g in later.groupby(later.date.str.slice(0, 7)):
        reports.append(metrics("later_" + month, g, "Regime_original", len(g)))
    results = pd.DataFrame(reports)
    results.to_csv(out / "scores.csv", index=False)
    pd.DataFrame(bootstrap).to_csv(out / "intervalles.csv", index=False)
    pd.DataFrame(bounds).to_csv(out / "bornes.csv", index=False)
    count = (
        books.groupby(
            ["case", "route", "strict_status", "observed_status"], dropna=False
        )
        .agg(carnets=("n", "size"), prix=("n", "sum"))
        .reset_index()
    )
    count.to_csv(out / "couverture.csv", index=False)
    print(
        results[["case", "ref", "n", "population", "rmse_v2", "rmse_ref", "gain_pct"]]
        .round(5)
        .to_string(index=False),
        flush=True,
    )
    print(count.to_string(index=False), flush=True)
