"""Recalibrate eSSVI and SANOS from visible TXO quotes in an isolated process."""

import argparse
import gzip
import json
from pathlib import Path
import sys

# The archived common worker utilities are shared with the V2 study.
# Prefer the full SANOS module in this directory to the small V2 kernel.
sys.path.append(str(Path(__file__).resolve().parents[1] / "benchmark/v2/core"))
from common import CASES, data, dump, key, np, pd, pool_map, tag, tqdm
import essvi
import sanos
from better_dupire import Engine
from better_dupire.model import black_otm
from better_dupire.prior import observations


def predict(days, fits):
    frames = []
    diagnostics = []
    for day, folds in days.items():
        for i, f in enumerate(folds):
            b = f.test
            if set(f.train.k).intersection(b.k):
                raise ValueError("Overlapping training and test strikes")
            leg = dict(case=f.case, date=int(f.day), days=round(365 * b.t))
            record = dict(**leg, k=b.k, cp=b.cp, f=b.f, d=b.d, bid=b.bid, ask=b.ask)
            for model in ("eSSVI", "SANOS", "SANOS_box"):
                fit = fits[day][model][i]
                if model == "eSSVI":
                    if fit["status"] <= 0:
                        raise RuntimeError(f"eSSVI solver failed on {day}")
                    time_value = black_otm(b.x, essvi.std(b.x, fit["params"]))
                else:
                    time_value = sanos.price(b.x, fit)
                record[model] = b.intrinsic + b.f * b.d * time_value
                diagnostics.append(
                    dict(
                        **leg,
                        model=model,
                        **{
                            k: v
                            for k, v in fit.items()
                            if k not in ("support", "mass", "params")
                        },
                    )
                )
            frames.append(pd.DataFrame(record))
    frame = pd.concat(frames, ignore_index=True)
    cols = ["eSSVI", "SANOS", "SANOS_box"]
    if (
        len(frame) != 70974
        or frame.duplicated(["case", "date", "days", "k", "cp"]).any()
        or not np.isfinite(frame[cols]).all().all()
    ):
        raise ValueError("Incomplete comparator panel")
    return frame, pd.DataFrame(diagnostics)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6, choices=range(1, 62), metavar="N")
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    _, val, folds = data()
    test = [f for f in folds if f.case in CASES]
    if not all(f.day >= 20250101 for f in test):
        raise ValueError("Wrong test dates")
    # Independent comparator reference used CPU IV inversion in JCF 1.
    e = Engine("cpu")
    train = {
        tag(key(f)): observations(f.train, e)
        for f in tqdm(val, desc="IV 2023-24", unit="book")
    }
    values = pool_map(
        sanos.validation_job,
        sanos.make_jobs(val, train),
        args.workers,
        "SANOS validation",
    )
    stats = sanos.scores(val, values)
    stats.to_csv(out / "validation_sanos.csv", index=False)
    profiles = {
        case: sanos.GRID[int(g.loc[g["rmse"].idxmin(), "index"])]
        for case, g in stats.groupby("case")
    }
    dump(
        out / "selection.json",
        dict(device=e.verify()["device"], end=20241231, profiles=profiles),
    )
    days = sanos.dates(test)
    # Child processes receive only the training observations and selected profile.
    jobs = {
        day: ([observations(f.train, e) for f in g], profiles[g[0].case])
        for day, g in days.items()
    }
    fits = pool_map(essvi.test_day, jobs, args.workers, "Joint eSSVI and SANOS")
    frame, diag = predict(days, fits)
    with gzip.open(out / "fits.json.gz", "wt", encoding="utf-8") as dst:
        json.dump(fits, dst, allow_nan=False, default=lambda x: x.item())
    diag.to_csv(out / "solvers.csv", index=False)
    (out / "etude").mkdir()
    frame.to_csv(out / "etude/monthly.csv.gz", index=False)
    print("Comparator prices", len(frame), profiles, flush=True)


if __name__ == "__main__":
    main()
