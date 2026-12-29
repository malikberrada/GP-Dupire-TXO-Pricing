"""Aggregate predictions only after calibration. Every score has an explicit population."""

from env2 import np, pd, CASES, key, tag, dump
from better_dupire.scoring import summarize, bootstrap
import audit, svi, gzip, json
import statistics2

COMMON = [
    "Dupire_v2",
    "Dupire_cv",
    "Dupire_static",
    "Mix_before",
    "Mix_static",
    "Dupire_opt",
    "GP_opt",
    "Dupire",
    "GP_raw",
    "NoHistory",
    "SVI",
    "SVI_plus",
    "SVI_hist",
    "SVI_hist_plus",
]


def models(case):
    return COMMON + (["SVI_reg"] if case == "sparse" else [])


def store(file, obj):
    with gzip.open(file, "wt", encoding="utf-8") as fh:
        json.dump(
            obj, fh, allow_nan=False, separators=(",", ":"), default=lambda a: a.item()
        )


def assemble(table, folds, observed, pred, refit, anchors, regular):
    parts = []
    index = table.groupby(["case", "date", "days"]).indices
    sol = []
    for f in folds:
        k = key(f)
        name = tag(k)
        o = observed[name]
        b = f.test
        base = dict(case=k[0], date=k[1], days=k[2], atm=o[-1])
        solutions = refit[name].copy()
        if f.case == "sparse":
            solutions["SVI_reg"] = regular[name][0]
        monthly = f.case in CASES
        if monthly:
            book = table.iloc[index[k]].copy()
            for col, v in pred[name].items():
                book[col] = v
            book["position"] = np.select(
                [b.k < f.train.k.min(), b.k > f.train.k.max()],
                ["left", "right"],
                default="interior",
            )
        for label, r in solutions.items():
            fields = dict(
                **base,
                model=label,
                **{u: v for u, v in r.items() if u != "params"},
                **dict(zip(("a", "beta", "rho", "m", "sigma"), r["params"])),
            )
            if anchors and label != "SVI_reg":
                hist = label == "SVI_hist_plus"
                fields["old_status"] = int(anchors[name][1][1 + int(hist)])
                if monthly:
                    first = 4 + 5 * int(hist)
                    init = anchors[name][0]
                    oldprice = b.intrinsic + b.f * b.d * svi.prices(
                        (init[0],), b.x, init[first : first + 5]
                    )
                    if (
                        np.max(abs(oldprice - book["SVI_hist" if hist else "SVI"]))
                        > 1.0e-5
                    ):
                        raise ArithmeticError("Incorrect SVI initialization")
            sol.append(fields)
            if monthly:
                book[label] = b.intrinsic + b.f * b.d * svi.prices(o, b.x, r["params"])
        if monthly:
            parts.append(book)
    return pd.concat(parts, ignore_index=True), pd.DataFrame(sol)


def metrics(frame):
    result = []
    years = []
    for case, m in frame.groupby("case"):
        names = models(case)
        audit.check_table(m, names, False)
        result.append(summarize(m, names))
        for year, g in m.groupby(m.date // 10000):
            years.append(summarize(g, names).assign(year=year))
    wings = []
    sparse = frame[frame.case == "sparse"]
    for loc in ["left", "right", "interior", "outside"]:
        q = sparse[
            sparse.position.ne("interior")
            if loc == "outside"
            else sparse.position.eq(loc)
        ]
        if len(q):
            wings.append(summarize(q, models("sparse")).assign(position=loc))
    return tuple(pd.concat(x, ignore_index=True) for x in (result, years, wings))


def certs(laws, m, quiet=True):
    results = []
    for col, terms in laws.items():
        data = {}
        for k, v in terms.items():
            c, d, t = k.split("_")
            data[f"monthly/{c}/{d}/{t}/v2"] = v
        cert = audit.verify_laws(data, m.assign(Dupire=m[col]), quiet).assign(model=col)
        if len(cert) != 1312 or cert.calendar_pair.sum() != 468:
            raise ArithmeticError("Expected 1312 monthly laws and 468 calendar pairs")
        results.append(cert)
    return pd.concat(results, ignore_index=True)


def export(out, df, sol, laws, quiet=False):
    df.to_csv(out / "predictions.csv.gz", index=False)
    sol.to_csv(out / "solvers.csv", index=False)
    store(out / "laws.json.gz", laws)
    scores, years, wings = metrics(df)
    for name, tab in (("scores", scores), ("years", years), ("wings", wings)):
        tab.to_csv(out / (name + ".csv"), index=False)
    audit.check_table(df, COMMON)
    certs(laws, df, quiet).to_csv(out / "certificates.csv", index=False)
    tables = [
        audit.convex(g, models(c), quiet=quiet, full=False)
        for c, g in df.groupby("case")
    ]
    joined = [
        pd.concat([a for a in z if len(a)], ignore_index=True)
        if any(len(a) for a in z)
        else z[0]
        for z in zip(*tables)
    ]
    for nm, tab in zip(("convexity", "violations", "sensitivity"), joined):
        tab.to_csv(out / (nm + ".csv"), index=False)
    if (
        joined[0]
        .loc[
            joined[0].model.isin(["Dupire_v2", "Dupire_static", "Dupire_cv", "Dupire"]),
            "violations",
        ]
        .sum()
    ):
        raise ArithmeticError("Convexity checks failed")
    record = {}
    for name, g in sol.groupby("model"):
        rec = dict(
            books=len(g),
            failures=int((~g.success).sum()),
            final_limits=int(g.status.eq(0).sum()),
            attempts_at_limit=int(g.exhausted_starts.sum()),
            on_bound=int(g.on_bound.gt(0).sum()),
            max_scaled_gradient=g.scaled_gradient.max(),
        )
        if name != "SVI_reg" and "old_status" in g:
            rec.update(
                old_limit=int(g.old_status.eq(0).sum()),
                recovered=int((g.old_status.eq(0) & g.success).sum()),
                worse_cost=int((g.cost > g.old_cost + 1.0e-9 * (1 + g.old_cost)).sum()),
            )
        record[name] = rec
    dump(out / "solvers.json", record)
    if any(x["failures"] or x.get("worse_cost") for x in record.values()):
        raise ArithmeticError("Solver diagnostic failed")
    print(
        scores[["case", "model", "n", "rmse", "mae", "inside_pct"]]
        .round(5)
        .to_string(index=False),
        flush=True,
    )
    return scores


def infer(out, df, quiet=False):
    out_ci = statistics2.compare(df, quiet=quiet)
    out_ci.to_csv(out / "bootstrap.csv", index=False)
    # Same seeds, block length and order of the original two masks.
    ci0 = bootstrap(df, ["Dupire_opt", "Dupire"], 3000, 20, 7761918, lambda *a: None)
    ci1 = bootstrap(
        df,
        ["Dupire_v2", "Dupire", "GP_raw", "GP_opt"],
        3000,
        20,
        7761918,
        lambda *a: None,
    )
    pd.concat([ci0, ci1], ignore_index=True).to_csv(
        out / "original_protocol.csv", index=False
    )
    report = out_ci[(out_ci.family > 0) & (out_ci.block == 20)]
    print(
        report[
            [
                "case",
                "model",
                "ref",
                "gain_pct",
                "lo95",
                "hi95",
                "lo_family",
                "hi_family",
            ]
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )
