"""Paired, per-date SSE inference. No iid assumptions on strikes."""

from env2 import np, pd, CASES, tqdm

SEED = 7761918
BLOCKS = (10, 20, 40)
PRIMARY = {
    "distributed": [("Dupire_v2", "GP_raw")],
    "sparse": [
        ("Dupire_v2", "GP_raw"),
        ("Dupire_v2", "Dupire"),
        ("Dupire_v2", "GP_opt"),
        ("SVI_reg", "SVI"),
        ("SVI_reg", "SVI_plus"),
    ],
}
FAMILY = sum(map(len, PRIMARY.values()))


def pairs(c):
    result = list(PRIMARY[c])
    for a in ("Dupire_v2", "Dupire_static"):
        for b in (
            "GP_raw",
            "GP_opt",
            "Dupire",
            "Dupire_opt",
            "Mix_before" if a == "Dupire_v2" else "Mix_static",
        ):
            if (a, b) not in result:
                result.append((a, b))
    result.extend(
        [
            ("Dupire_v2", "Dupire_static"),
            ("Dupire_opt", "Dupire"),
            ("Dupire", "NoHistory"),
        ]
    )
    if c == "sparse":
        result.extend(
            [
                ("SVI_reg", "SVI_hist"),
                ("SVI_reg", "SVI_hist_plus"),
                ("Dupire_v2", "SVI_reg"),
            ]
        )
    return result


def compare(df, reps=12000, quiet=False):
    if set(df.case) != set(CASES) or reps < 1000:
        raise ValueError("Two masks, >=1000 draws")
    rows = []
    with tqdm(
        total=len(BLOCKS) * reps * 2,
        desc="Bootstrap par dates",
        unit="tirage",
        disable=quiet,
        dynamic_ncols=True,
    ) as bar:
        for c, g in df.groupby("case", sort=True):
            tests = pairs(c)
            names = list(dict.fromkeys(x for z in tests for x in z))
            y = (g.bid + g.ask) / 2
            sse = (
                g[names]
                .sub(y, axis=0)
                .pow(2)
                .groupby(g.date, sort=True)
                .sum(min_count=1)
                .to_numpy()
            )
            n = len(sse)
            if n < max(BLOCKS) or not np.isfinite(g[names].to_numpy()).all():
                raise ValueError("Incomplete")
            for block in BLOCKS:
                rng = np.random.default_rng(SEED)
                draws = []
                for start in range(0, reps, 100):
                    r = min(100, reps - start)
                    starts = rng.integers(0, n, size=(r, (n + block - 1) // block))
                    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(r, -1)[
                        :, :n
                    ]
                    draws.append(sse[idx].sum(1))
                    bar.update(r)
                z = np.vstack(draws)
                for a, b in tests:
                    i, j = names.index(a), names.index(b)
                    gain = 100 * (1 - np.sqrt(sse[:, i].sum() / sse[:, j].sum()))
                    samples = 100 * (1 - np.sqrt(z[:, i] / z[:, j]))
                    primary = (a, b) in PRIMARY[c]
                    limits = np.quantile(
                        samples, [0.025, 0.975, 0.025 / FAMILY, 1 - 0.025 / FAMILY]
                    )
                    rows.append(
                        dict(
                            case=c,
                            model=a,
                            ref=b,
                            gain_pct=gain,
                            lo95=limits[0],
                            hi95=limits[1],
                            family=FAMILY if primary else 0,
                            lo_family=limits[2] if primary else np.nan,
                            hi_family=limits[3] if primary else np.nan,
                            dates=n,
                            rows=len(g),
                            winning_dates=int((sse[:, i] < sse[:, j]).sum()),
                            block=block,
                            reps=reps,
                            seed=SEED,
                        )
                    )
    return pd.DataFrame(rows)
