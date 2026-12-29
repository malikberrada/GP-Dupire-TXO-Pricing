"""Recompute the timing and coverage statements from row-level reference files."""

import csv
from hashlib import sha256
from pathlib import Path
from statistics import median

import pytest

ROOT = Path(__file__).resolve().parents[1]
WIN = ROOT / "reference/windows"
if not WIN.is_dir():
    pytest.skip("Source checkout only", allow_module_level=True)


def read(rel):
    with (WIN / rel).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def test_original_terminal():
    src = ROOT / "research/benchmark/origin/terminal.py"
    assert sha256(src.read_bytes()).hexdigest() == (
        "80cc148f51d04a54790995de5a77031097732b16e2bbeb1ecbfb009e2459ff3a"
    )


def test_paired_timing():
    data = read("timing/temps.csv")
    assert [r["device"] for r in sorted(data, key=lambda r: int(r["order"]))] == [
        "cpu",
        "cuda",
        "cuda",
        "cpu",
        "cpu",
        "cuda",
    ]
    assert all(r["monthly"] == "70974" and r["archive_pass"] == "True" for r in data)
    pairs = sorted({r["pair"] for r in data})
    assert len(pairs) == 3
    for score in read("timing/acceleration.csv"):
        metric = score["metric"]
        t = {(r["pair"], r["device"]): float(r[metric]) for r in data}
        ratios = [t[p, "cpu"] / t[p, "cuda"] for p in pairs]
        assert median(ratios) == pytest.approx(
            float(score["paired_speedup_median"]), rel=1e-12
        )
        assert median(100 * (1 - 1 / x) for x in ratios) == pytest.approx(
            float(score["median_time_saved_pct"]), abs=1e-10
        )
        for device in ("cpu", "cuda"):
            assert median(t[p, device] for p in pairs) == pytest.approx(
                float(score[f"{device}_median_s"]), rel=1e-12
            )


def test_scope_totals():
    routes = read("paired/couverture.csv")
    scores = read("paired/scores.csv")
    for scope, expected in {
        "strict": (833, 40661),
        "today": (1292, 70021),
        "full": (1312, 70974),
    }.items():
        result = [s for s in scores if s["design"] == "matched" and s["scope"] == scope]
        assert len(result) == 2
        assert (
            sum(int(r["books"]) for r in result),
            sum(int(r["n"]) for r in result),
        ) == expected
        for r in result:
            rows = [
                q
                for q in routes
                if q["case"] == r["case"]
                and (
                    scope == "full"
                    or (scope == "today" and q["delay"] == "0")
                    or q["route"] == "strict"
                )
            ]
            assert sum(int(q["prices"]) for q in rows) == int(r["n"])
            gain = 100 * (1 - float(r["rmse_v2"]) / float(r["rmse_ref"]))
            assert gain == pytest.approx(float(r["gain_pct"]), abs=1e-11)


def test_v2_headline_intervals():
    scores = {
        (s["case"], s["model"]): float(s["rmse"]) for s in read("01cu-1/v2/scores.csv")
    }
    intervals = [
        s
        for s in read("01cu-1/v2/bootstrap.csv")
        if s["model"] == "Dupire_v2" and s["ref"] == "GP_raw" and s["block"] == "20"
    ]
    assert len(intervals) == 2
    for r in intervals:
        case = r["case"]
        gain = 100 * (1 - scores[case, "Dupire_v2"] / scores[case, "GP_raw"])
        assert gain == pytest.approx(float(r["gain_pct"]), abs=1e-11)
        assert float(r["lo95"]) < gain < float(r["hi95"])
        assert (float(r["lo95"]) > 0) == (case == "sparse")
