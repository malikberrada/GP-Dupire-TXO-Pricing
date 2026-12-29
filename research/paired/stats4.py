"""Single date as the resampling unit. No pooling across the two masks."""

import numpy as np
import pandas as pd
from base4 import CASES
from tqdm import tqdm

SEED = 7761918
REPS = 12000
BLOCKS = (10, 20, 40)


def draw(s, b):
    n = len(s)
    rng = np.random.default_rng(SEED)
    pos = rng.integers(n, size=(REPS, (n + b - 1) // b))
    w = np.full(pos.shape[1], b)
    w[-1] = n - (pos.shape[1] - 1) * b
    cum = np.vstack((np.zeros((1, 2)), np.tile(s, (2, 1)).cumsum(axis=0)))
    x = (cum[pos + w] - cum[pos]).sum(axis=1)
    return np.quantile(
        100 * (1 - np.sqrt(x[:, 0] / x[:, 1])),
        [0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4, 0.025 / 12, 1 - 0.025 / 12],
    )


def table(m, quiet=False):
    summaries = []
    ci = []
    by_day = []
    robust = []
    for case in CASES:
        g = m[m.case == case]
        pools = {
            "full": g,
            "today": g[g.age == 0],
            "prior": g[g.age > 0],
            "strict": g[g.route == "strict"],
            "available_JCF3": g[g.route.isin(["visible", "strict"])],
            "extended_only": g[~g.route.isin(["visible", "strict"])],
        }
        for label in ["visible", "subset", "expanded", "temporal", "temporal_split"]:
            pools["route_" + label] = g[g.route == label]
        for scope, b in pools.items():
            if len(b) == 0:
                continue
            for name, x, y in [
                ("fixed", "Dupire_b3", "Regime_continuite"),
                ("matched", "Dupire_commun", "Regime_recalibre"),
                ("refit", "Dupire_b3", "Regime_recalibre"),
            ]:
                mid = (b.bid + b.ask) * 0.5
                error = b[[x, y]].sub(mid, axis=0)
                a, r = np.sqrt(error.pow(2).mean())
                s = dict(
                    case=case,
                    scope=scope,
                    design=name,
                    dupire=x,
                    reference=y,
                    books=len(b.drop_duplicates(["date", "days"])),
                    dates=b.date.nunique(),
                    n=len(b),
                    rmse_v2=a,
                    rmse_ref=r,
                    gain_pct=100 * (1 - a / r),
                    mae_v2=error[x].abs().mean(),
                    mae_ref=error[y].abs().mean(),
                    inside_v2_pct=100 * b[x].between(b.bid - 1e-5, b.ask + 1e-5).mean(),
                    inside_ref_pct=100
                    * b[y].between(b.bid - 1e-5, b.ask + 1e-5).mean(),
                )
                summaries.append(s)
                if scope not in ("full", "today", "strict") or name == "refit":
                    continue
                d = error.pow(2).groupby(b.date).sum()
                d.columns = ["sse_v2", "sse_regime"]
                d["count"] = b.groupby("date").size()
                d["case"] = case
                d["design"] = name
                d["scope"] = scope
                by_day.append(d.reset_index())
                for length in tqdm(
                    BLOCKS,
                    desc="Bootstrap " + scope + " " + case + " " + name,
                    unit="bloc",
                    disable=quiet,
                ):
                    lo, hi, lf, hf, l12, h12 = draw(
                        d[["sse_v2", "sse_regime"]].to_numpy(), length
                    )
                    ci.append(
                        dict(
                            scope=scope,
                            case=case,
                            design=name,
                            block=length,
                            replications=REPS,
                            gain_pct=s["gain_pct"],
                            lo95=lo,
                            hi95=hi,
                            lo_bonf4=lf,
                            hi_bonf4=hf,
                            lo_bonf12=l12,
                            hi_bonf12=h12,
                        )
                    )
                loss = d[["sse_v2", "sse_regime"]]
                deleted = (
                    loss.groupby(loss.index // 100)
                    .sum()
                    .rsub(loss.sum(), axis="columns")
                )
                gg = 100 * (1 - np.sqrt(deleted.sse_v2 / deleted.sse_regime))
                eq = loss.div(d["count"], axis="index").mean()
                top = d.sse_regime.idxmax()
                prior_sse = error.loc[b.age.gt(0), y].pow(2).sum()
                robust.append(
                    dict(
                        scope=scope,
                        case=case,
                        design=name,
                        prior_sse_share_pct=100 * prior_sse / d.sse_regime.sum(),
                        largest_regime_date=top,
                        largest_date_sse_pct=100
                        * d.sse_regime.max()
                        / d.sse_regime.sum(),
                        min_omit_month=gg.min(),
                        max_omit_month=gg.max(),
                        positive_exclusions=(gg > 0).sum(),
                        equal_dates_gain=100 * (1 - np.sqrt(eq.sse_v2 / eq.sse_regime)),
                    )
                )
    return {
        "scores": pd.DataFrame(summaries),
        "intervalles": pd.DataFrame(ci),
        "par_date": pd.concat(by_day, ignore_index=True),
        "robustesse": pd.DataFrame(robust),
    }
