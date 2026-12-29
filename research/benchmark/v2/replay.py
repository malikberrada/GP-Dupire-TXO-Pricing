"""Replay on the native 1.0.0 export only. No dependence on a previous add-on."""

from env2 import np, pd, tag, key, Config, tqdm, CASES, black_otm, Path, dump
import contextlib, tempfile, zipfile
import audit, opt
from sanos import dates
from better_dupire.prior import posterior
from better_dupire.model import fit


@contextlib.contextmanager
def native(source):
    p = Path(source)
    if p.is_dir():
        raw = p / "native" if (p / "native").is_dir() else p
        if not (raw / "protocol.json").exists():
            raise ValueError("Expected runs/win or runs/win/native")
        yield raw
        return
    if not p.is_file():
        raise FileNotFoundError(p)
    with (
        tempfile.TemporaryDirectory(prefix="bdr_") as directory,
        zipfile.ZipFile(p) as z,
    ):
        # Select only declared data files. Never run code or unpickle anything from an archive.
        roots = [
            v.filename[: -len("native/protocol.json")]
            for v in z.infolist()
            if v.filename.endswith("native/protocol.json")
        ]
        if len(roots) != 1:
            raise ValueError("Need a single native folder in ZIP")
        for part in (
            "native/protocol.json",
            "native/run.json",
            "native/status.json",
            "native/monthly_prices.csv.gz",
            "native/paper_prices.csv",
            "native/later_prices.csv",
            "native/prior.json",
            "native/selected.json",
            "native/validation_distributed.csv",
            "native/validation_sparse.csv",
            "courbes/bilan.json",
            "courbes/dupire.json.gz",
            "courbes/windows.npz",
            "courbes/solveurs.csv",
        ):
            item = z.getinfo(roots[0] + part)
            if item.file_size > 100_000_000:
                raise ValueError("Unexpected size")
            dest = Path(directory) / part
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(z.read(item))
        yield Path(directory) / "native"


def check(source, folds):
    table = audit.tables(source)[0]
    audit.check_table(table, ["Dupire", "GP_raw", "SVI", "SVI_hist"])
    indices = table.groupby(["case", "date", "days"]).indices
    for f in folds:
        h = table.iloc[indices[key(f)]]
        g = f.test
        for name in ["k", "cp", "bid", "ask"]:
            if not np.array_equal(h[name].to_numpy(), getattr(g, name)):
                raise ValueError("Different market on " + tag(key(f)))
        if max(abs(h.d - g.d).max(), abs(h.f - g.f).max()) > 1e-10:
            raise ValueError("Inconsistent carry")
    if len(indices) != len(folds):
        raise ValueError("Incomplete book list")
    return table


def compare(table):
    rows = []
    benchmark = {"distributed": (10.4911, 9.6623), "sparse": (87.7155, 26.7436)}
    for c in CASES:
        g = table[table.case == c]
        y = (g.bid + g.ask) / 2
        a, b = [
            np.sqrt(np.mean((g[name] - y) ** 2)) for name in ["NoHistory", "Dupire"]
        ]
        rows.append(
            dict(
                case=c,
                n=len(g),
                dates=g.date.nunique(),
                without_history=a,
                with_history=b,
                gain_pct=100 * (1 - b / a),
                match_at_4dp=bool(
                    (round(float(a), 4), round(float(b), 4)) == benchmark[c]
                ),
            )
        )
    return pd.DataFrame(rows)


def ablation(folds, obs, prior, base, e, table, out, old=None, quiet=False):
    zero = opt.flat_prior()
    ids = table.groupby(["case", "date", "days"]).indices
    result = []
    drift = {k: 0.0 for k in ("GP_raw", "Dupire")}
    for group in tqdm(
        dates(folds).values(),
        desc="Ablation a reglages fixes",
        unit="jour",
        disable=quiet,
        dynamic_ncols=True,
    ):
        c = group[0].case
        cfg = Config(**base[c])
        specs = [("Dupire", cfg, prior), ("NoHistory", cfg, zero)]
        if old is not None:
            specs.append(("Dupire_opt", old[c], prior))
        prev = {}
        for f in group:
            b = f.test
            o = obs[tag(key(f))]
            h = table.iloc[ids[key(f)]].copy()
            for name, conf, pr in specs:
                sl = fit(f.train, conf, e, pr, prev.get(name), o)
                prev[name] = sl
                values = sl.price(b.k, b.cp)
                if name == "Dupire":
                    drift[name] = max(drift[name], float(abs(values - h[name]).max()))
                h[name] = values
                if name != "NoHistory":
                    label = "GP_raw" if name == "Dupire" else "GP_opt"
                    s = posterior(o, b.t, b.x, pr, conf)
                    raw = b.intrinsic + b.f * b.d * black_otm(b.x, s)
                    if label == "GP_raw":
                        drift[label] = max(
                            drift[label], float(abs(raw - h[label]).max())
                        )
                    h[label] = raw
            result.append(h)
    full = pd.concat(result, ignore_index=True)
    summ = compare(full)
    summ.to_csv(out / "ablation.csv", index=False)
    full[
        [
            "case",
            "date",
            "days",
            "f",
            "d",
            "k",
            "cp",
            "bid",
            "ask",
            "NoHistory",
            "Dupire",
            "GP_raw",
        ]
    ].to_csv(out / "ablation_prices.csv.gz", index=False)
    dump(
        out / "ablation.json",
        dict(
            max_abs_drift=drift,
            match_at_4dp=bool(summ.match_at_4dp.all()),
            base=base,
            prior_n=prior["books"],
        ),
    )
    print(summ.round(4).to_string(index=False), flush=True)
    if max(drift.values()) > 1e-5 or not summ.match_at_4dp.all():
        raise ArithmeticError("Ablation DIFF. Inspect ablation.json")
    print("ABLATION PASS", flush=True)
    return full
