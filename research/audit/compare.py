"""Measure cross-platform drift. Never replace a local fit by an archived price."""

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KEY = ["case", "date", "days", "k", "cp"]
TOL = 1.0e-5


def load(path):
    return (
        pd.read_csv(path, float_precision="round_trip")
        .set_index(KEY, verify_integrity=True)
        .sort_index()
    )


def compare(local, ref, columns):
    if len(local) != 70974 or not ref.index.equals(local.index):
        raise ValueError("Mismatched contracts")
    if not np.allclose(
        local[["bid", "ask", "d", "f"]],
        ref[["bid", "ask", "d", "f"]],
        rtol=0,
        atol=1e-10,
    ):
        raise ValueError("Market inputs differ")
    rows = []
    for col in columns:
        for case, group in local.groupby(level="case"):
            for scope in ["full", "strict"] if col == "Regime_recalibre" else ["full"]:
                part = group if scope == "full" else group[group.route == "strict"]
                right = ref.loc[part.index, col]
                mid = (part.bid + part.ask) * 0.5
                err = (part[col] - right).abs()
                if len(err) == 0 or not np.isfinite(err).all():
                    raise ValueError("Incomplete outputs for " + col)
                rows.append(
                    dict(
                        case=case,
                        scope=scope,
                        model=col,
                        n=len(err),
                        tolerance=TOL,
                        local_rmse=float(np.sqrt(np.mean((part[col] - mid) ** 2))),
                        reference_rmse=float(np.sqrt(np.mean((right - mid) ** 2))),
                        max_price_gap=err.max(),
                        outside=int((err > TOL).sum()),
                        books_outside=len(err[err > TOL].groupby(level=KEY[:3])),
                    )
                )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paired", type=Path, required=True)
    p.add_argument("--comparators", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    x = load(a.paired / "prix.csv.gz")
    ref = load(ROOT / "reference/windows/paired/prix.csv.gz")
    if not x.route.equals(ref.route):
        raise ValueError(
            "Different routing. Compare carnets.csv before interpreting scores."
        )
    rows = compare(x, ref, ["Dupire_b3", "Dupire_commun", "Regime_recalibre"])
    if a.comparators:
        sub = "etude/monthly.csv.gz"
        rows += compare(
            load(a.comparators / sub),
            load(ROOT / "reference/comparators" / sub),
            ["eSSVI", "SANOS", "SANOS_box"],
        )
    t = pd.DataFrame(rows)
    t.to_csv(a.out / "price_drift.csv", index=False)
    print(t.to_string(index=False))
    core = t[(t.model.isin(["Dupire_b3", "Dupire_commun"])) | (t.scope == "strict")]
    same = bool((t.outside == 0).all())
    summary = dict(
        all_prices_within_tolerance=same,
        core_within_tolerance=bool((core.outside == 0).all()),
        price_tolerance=TOL,
        scope="Local recalibration compared to archived prices. See price_drift.csv for all solver differences.",
    )
    (a.out / "comparison.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    if not summary["core_within_tolerance"]:
        raise ValueError("Core prices outside tolerance. Review price_drift.csv.")
    if not same:
        print(
            "Numerical differences outside the core checks. See price_drift.csv.",
            flush=True,
        )


if __name__ == "__main__":
    main()
