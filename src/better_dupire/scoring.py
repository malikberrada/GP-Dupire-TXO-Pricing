"""Paired comparisons, retained by date so no leg is treated as an independent session."""

import numpy as np
import pandas as pd


def frame(f, pred):
    b = f.test
    out = pd.DataFrame(
        dict(
            case=f.case,
            date=f.day,
            days=round(365 * b.t),
            f=b.f,
            d=b.d,
            k=b.k,
            cp=b.cp,
            bid=b.bid,
            ask=b.ask,
            **pred,
        )
    )
    if not np.isfinite(out[list(pred)].to_numpy()).all():
        raise ValueError("Missing predictions")
    return out


def summarize(table, models):
    result = []
    for case, h in table.groupby("case", sort=False):
        for model in models:
            e = (h[model] - 0.5 * (h.bid + h.ask)).abs()
            gap = (e - 0.5 * (h.ask - h.bid)).clip(lower=0)
            result.append(
                dict(
                    case=case,
                    model=model,
                    dates=h.date.nunique(),
                    n=len(h),
                    rmse=np.mean(e**2) ** 0.5,
                    mae=e.mean(),
                    inside=int((gap <= 1e-5).sum()),
                    inside_pct=100 * (gap <= 1e-5).mean(),
                    outside=gap.mean(),
                    p95=np.quantile(e, 0.95),
                )
            )
    return pd.DataFrame(result)


def bootstrap(table, models, reps, block, seed, progress):
    """Circular moving blocks of eligible sessions, with all contracts from each date."""
    rng = np.random.default_rng(seed)
    rows = []
    for case, h in table.groupby("case", sort=False):
        err = h[models].sub((h.bid + h.ask) / 2, axis=0) ** 2
        sse = err.groupby(h.date).sum().to_numpy()
        n = len(sse)
        if n < 2:
            continue
        b = min(block, n)
        gains = []
        for i in range(0, reps, 100):
            m = min(100, reps - i)
            start = rng.integers(0, n, (m, (n + b - 1) // b))
            j = (start[:, :, None] + np.arange(b)) % n
            totals = sse[j.reshape(m, -1)[:, :n]].sum(axis=1)
            gains.append(
                100 * (1 - np.sqrt(totals[:, :1] / np.maximum(1e-30, totals[:, 1:])))
            )
            progress(m, case)
        gains = np.vstack(gains)
        total = sse.sum(0)
        for j, baseline in enumerate(models[1:]):
            low, high = np.quantile(gains[:, j], [0.025, 0.975])
            rows.append(
                dict(
                    case=case,
                    model=models[0],
                    reference=baseline,
                    gain_pct=100 * (1 - np.sqrt(total[0] / total[j + 1])),
                    lo95=low,
                    hi95=high,
                    winning_dates=int((sse[:, 0] < sse[:, j + 1]).sum()),
                    dates=n,
                    block=b,
                    reps=reps,
                )
            )
    return pd.DataFrame(rows)
