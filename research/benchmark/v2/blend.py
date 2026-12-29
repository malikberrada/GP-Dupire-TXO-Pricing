"""Weight joint observations conditional on visible prices and project a dense price target."""

from env2 import np, pd, tag, key, Config, tqdm, CASES, black_otm, Surface
from better_dupire.model import _project
from better_dupire.experiment import check_surface
from experts import config_grid, basis, simplex
from memory import profiles, filter_day
from sanos import dates

PENALTIES = (0.0003, 0.003, 0.03)
PROJECT = ((0.135, 9e-6), (0.225, 0.00025), (0.30, 0.0015))


def price_features(entries, prior, cfg, static, dynamic, state):
    hist = filter_day(entries, prior, cfg, dynamic, state) if dynamic else None
    ret = []
    for i, (o, t, x) in enumerate(entries):
        components = []
        if static:
            components.append(basis(o, t, x, prior, cfg, static))
        if dynamic:
            components.append(hist[i])
        ret.append(black_otm(x[:, None], np.column_stack(components)))
    return ret


def grid(o):
    return np.r_[np.exp(np.linspace(-5.0, 5.0, 101) * o[-1]), o[0]]


def project(b, o, tar, prices, config, engine, prev):
    # The average Black price is in the Black range. Use the original native IV
    # inverse so the unchanged quadratic projection receives precisely this price.
    std = engine.iv(tar, prices)
    if np.any(~np.isfinite(std)) or (std <= 0).any():
        raise ValueError("Invalid target for the mixture")
    return _project(b, o, tar, std, config, engine, prev)


def pack(w, static, dynamic, cfg, proj, ridge):
    keep = np.flatnonzero(w > 0)
    return dict(
        static=[static[i] for i in keep if i < len(static)],
        dynamic=[dynamic[i - len(static)] for i in keep if i >= len(static)],
        weights=w[keep].tolist(),
        members=keep.tolist(),
        cfg=cfg.to_dict(),
        kernel=proj[0],
        ridge=proj[1],
        blend_ridge=ridge,
    )


def get_config(m):
    return Config(**(m["cfg"] | {"kernel": m["kernel"], "ridge": m["ridge"]}))


def train(folds, obs, prior, base, e, quiet=False):
    if not folds or not all(20230101 <= f.day < 20250101 for f in folds):
        raise ValueError("Calibration weights must use 2023-24 only")
    rows = []
    log = []
    selection = {}
    for c in CASES:
        cfg = Config(**base[c])
        static = config_grid(c)
        dynamic = profiles(c)
        groups = dates([f for f in folds if f.case == c])
        state = {}
        errors = []
        years = []
        panels = []
        # Targets used only for validation. The price design has no access to bid/ask except via o.
        for g in tqdm(
            groups.values(),
            desc="GP " + c,
            unit="jour",
            disable=quiet,
            dynamic_ncols=True,
        ):
            entry = []
            for f in g:
                o = obs[tag(key(f))]
                query = f.test.x
                if f.day >= 20240101:
                    query = np.r_[query, grid(o)]
                entry.append((o, f.train.t, query))
            for f, (o, _, x), P in zip(
                g, entry, price_features(entry, prior, cfg, static, dynamic, state)
            ):
                b = f.test
                n = len(b.k)
                errors.append(b.intrinsic[:, None] + b.f * b.d * P[:n] - b.mid[:, None])
                years.extend([f.day // 10000] * n)
                if f.day >= 20240101:
                    panels.append((f, o, x[n:], P[n:].copy()))
        E = np.vstack(errors)
        yr = np.array(years)
        for ix, params in enumerate(static + dynamic):
            log.append(
                dict(
                    case=c,
                    member=ix,
                    kind="static" if ix < len(static) else "dynamic",
                    params=str(params),
                    n=len(E),
                    rmse=np.sqrt(np.mean(E[:, ix] ** 2)),
                    rmse_23=np.sqrt(np.mean(E[yr == 2023, ix] ** 2)),
                    rmse_24=np.sqrt(np.mean(E[yr == 2024, ix] ** 2)),
                )
            )
        selection[c] = {}
        for mode, N in [("static", len(static)), ("all", E.shape[1])]:
            opts = []
            E24 = E[yr == 2024, :N]
            for penalty in PENALTIES:
                w = simplex(E[yr == 2023, :N], penalty)
                for h, r in PROJECT:
                    opts.append(
                        (
                            penalty,
                            h,
                            r,
                            w,
                            Config(**(cfg.to_dict() | dict(kernel=h, ridge=r))),
                        )
                    )
            with tqdm(
                total=len(opts) * len(panels),
                desc="Projection 2024 " + c + " " + mode,
                unit="loi",
                disable=quiet,
                dynamic_ncols=True,
            ) as bar:
                scored = []
                for penalty, h, r, w, cfgp in opts:
                    cost = 0.0
                    drift = 0.0
                    n = 0
                    prev = None
                    d = None
                    for f, o, x, M in panels:
                        if f.day != d:
                            prev = None
                            d = f.day
                        prev = project(f.train, o, x, M[:, :N] @ w, cfgp, e, prev)
                        b = f.test
                        computed = prev.price(b.k, b.cp)
                        err = computed - b.mid
                        change = err - E24[n : n + len(err)] @ w
                        drift += change @ change
                        cost += err @ err
                        n += len(err)
                        bar.update()
                    row = dict(
                        case=c,
                        mode=mode,
                        penalty=penalty,
                        kernel=h,
                        ridge=r,
                        n_2024=n,
                        rmse_2024=np.sqrt(cost / n),
                        tracking_rmse=np.sqrt(drift / n),
                        before_projection=np.sqrt(
                            np.mean((E[yr == 2024, :N] @ w) ** 2)
                        ),
                        active_2023=int((w > 0).sum()),
                    )
                    scored.append(row)
                    rows.append(row)
            best = min(scored, key=lambda r: r["rmse_2024"])
            w = simplex(E[:, :N], best["penalty"])
            # Preserve the first, pure validation-RMSE rule as a named benchmark.
            if mode == "all":
                selection[c]["cv"] = pack(
                    w,
                    static,
                    dynamic,
                    cfg,
                    (best["kernel"], best["ridge"]),
                    best["penalty"],
                )
            selected = best
            if c == "distributed":
                selected = min(
                    (r for r in scored if r["penalty"] == best["penalty"]),
                    key=lambda r: r["tracking_rmse"],
                )
            selection[c][mode] = pack(
                w,
                static,
                dynamic,
                cfg,
                (selected["kernel"], selected["ridge"]),
                best["penalty"],
            )
    return selection, pd.DataFrame(log), pd.DataFrame(rows)


def fit_day(books, observed, cfg, prior, e, state, queries=None):
    if (
        not books
        or len(books) != len(observed)
        or np.any(np.diff([b.t for b in books]) <= 0)
    ):
        raise ValueError("Sorted nonempty day of tenors required")
    if queries is not None and len(queries) != len(books):
        raise ValueError("Mismatched observation grids")
    conf = get_config(cfg)
    entries = []
    for i, (b, o) in enumerate(zip(books, observed)):
        tar = grid(o)
        entries.append((o, b.t, tar if queries is None else np.r_[tar, queries[i]]))
    matrices = price_features(
        entries, prior, conf, cfg["static"], cfg["dynamic"], state
    )
    nodes = []
    pred = []
    targets = []
    for b, (o, _, x), M in zip(books, entries, matrices):
        w = np.array(cfg["weights"])
        if abs(w.sum() - 1) > 1e-10 or w.min() < 0:
            raise ValueError("Invalid simplex")
        n = len(grid(o))
        price = M @ w
        targets.append((x[:n], price[:n]))
        sl = project(b, o, x[:n], price[:n], conf, e, nodes[-1] if nodes else None)
        nodes.append(sl)
        pred.append(price[n:])
    return nodes, pred, targets


def test_models(folds, obs, selection, prior, e, quiet=False):
    if not all(f.day >= 20250101 and f.case in CASES for f in folds):
        raise ValueError("Monthly test required")
    states = {}
    out = {}
    record = {}
    checks = []
    paths = []
    last = {}
    for name, g in tqdm(
        dates(folds).items(),
        desc="Dupire 2 et variantes",
        unit="jour",
        disable=quiet,
        dynamic_ncols=True,
    ):
        day = g[0].day
        c = g[0].case
        if last.get(c, 0) >= day:
            raise ValueError("Backwards dates")
        last[c] = day
        books = [f.train for f in g]
        ob = [obs[tag(key(f))] for f in g]
        for mode, final, raw in [
            ("static", "Dupire_static", "Mix_static"),
            ("all", "Dupire_v2", "Mix_before"),
        ]:
            st = states.setdefault((c, mode), {})
            params = selection[c][mode]
            sls, ps, targets = fit_day(
                books, ob, params, prior, e, st, [f.test.x for f in g]
            )
            checks.append(
                dict(model=final, **check_surface(day, c, Surface(sls, books[0].f)))
            )
            for f, sl, v in zip(g, sls, ps):
                name = tag(key(f))
                b = f.test
                item = out.setdefault(name, {})
                item[raw] = b.intrinsic + v * b.f * b.d
                item[final] = sl.price(b.k, b.cp)
                record.setdefault(final, {})[name] = sl.record()
            if mode == "all":
                compare_cfg = selection[c]["cv"]
                # Same posterior, alternative projection only, no second state update.
                if (compare_cfg["kernel"], compare_cfg["ridge"]) == (
                    params["kernel"],
                    params["ridge"],
                ):
                    for f in g:
                        item = out[tag(key(f))]
                        item["Dupire_cv"] = item[final].copy()
                else:
                    # Reuse the prices on the projection grids.
                    prev = None
                    for f, o, (x, prices) in zip(g, ob, targets):
                        prev = project(
                            f.train, o, x, prices, get_config(compare_cfg), e, prev
                        )
                        out[tag(key(f))]["Dupire_cv"] = prev.price(f.test.k, f.test.cp)
            for ix, (m, V) in st.items():
                a, b = params["dynamic"][ix][3:5]
                paths.append(
                    dict(
                        case=c,
                        date=day,
                        profile=ix,
                        skew=a * m[0],
                        curve=b * m[1],
                        var_skew=a * a * V[0, 0],
                        var_curve=b * b * V[1, 1],
                    )
                )
    return out, record, pd.DataFrame(checks), pd.DataFrame(paths)
