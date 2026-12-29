"""Reproduce all seven paper masks and both subsequent episodes without using old prices as inputs."""

from base4 import np, pd, require


def replay(selection, engine, quiet):
    from episodes import extra

    first, later = extra(selection, engine, quiet)
    return dict(papier=first, temporel=later)


def audit(views, source):
    rows = []
    for name, n, keys in [
        ("papier", 1120, ["protocol", "contract"]),
        ("temporel", 878, ["date", "contract"]),
    ]:
        view = views[name]
        old = source.episode(name).set_index(keys, verify_integrity=True)
        active = view.set_index(keys, verify_integrity=True)
        require(
            len(old) == len(active) == n and old.index.isin(active.index).all(),
            "Rejeu incomplet " + name,
        )
        active = active.loc[old.index]
        for col in ["strike", "side", "bid", "ask", "ref_archive"]:
            require(
                np.array_equal(active[col], old[col]),
                "Cibles modifiées " + name + " " + col,
            )
        for col in ["Regime_original", "Dupire_v2"]:
            require(
                np.isfinite(active[col]).all()
                and (active[col] - old[col]).abs().max() < 1e-5,
                "Écart JCF 3 " + name + " " + col,
            )
        require(
            (active.Regime_original - active.ref_archive).abs().max() < 1e-5,
            "Écart au supplément " + name,
        )
        for label, g in (
            view.groupby("protocol") if name == "papier" else [("later", view)]
        ):
            mid = (g.bid + g.ask) / 2
            a, b = [
                np.sqrt(np.mean((g[t] - mid) ** 2))
                for t in ["Dupire_v2", "Regime_original"]
            ]
            rows.append(
                dict(
                    source=name,
                    case=label,
                    n=len(g),
                    rmse_v2=a,
                    rmse_ref=b,
                    gain_pct=100 * (1 - a / b),
                    max_ref_gap=(g.Regime_original - g.ref_archive).abs().max(),
                )
            )
    require(len(rows) == 8, "Masque absent")
    return pd.DataFrame(rows)
