"""Tests sans GPU. Ils ne servent jamais à estimer une durée de benchmark."""

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "v2"), str(ROOT / "v2" / "core")]
import pytest
import numpy as np
import pandas as pd
import match
import pipeline
import report
import bench_cli as run
import scores3
import episodes
from better_dupire.market import Book, Fold, paper
from better_dupire import Engine
from common import key, tag


def example():
    b = Book(
        100,
        1,
        1 / 12,
        [94, 96, 100, 101, 104, 106],
        [-1, -1, 1, 1, 1, 1],
        [2, 3, 5, 4.5, 3, 1],
        [3, 4, 6, 5.5, 4, 2],
    )
    f = Fold(20250102, "distributed", b.select([0, 2, 4, 5]), b.select([1, 3]))
    q = {
        (f.day, 30, k, int(cp)): (bid, ask)
        for k, cp, bid, ask in zip(b.k, b.cp, b.bid, b.ask)
    }
    for k, c in zip(f.train.k[:3], f.train.cp[:3]):
        q[f.day, 30, k, -int(c)] = (7, 8)
    return f, q


def test_plan():
    assert list(run.plan("both", 3, "cpu")) == [
        (1, "cpu"),
        (1, "cuda"),
        (2, "cuda"),
        (2, "cpu"),
        (3, "cpu"),
        (3, "cuda"),
    ]
    assert list(run.plan("cpu", 2, "cuda")) == [(1, "cpu"), (2, "cpu")]


def test_blind():
    f, q = example()
    pairs, lost = match.visible(f, q)
    assert len(pairs) == 3 and len(lost) == 1
    jobs, _, _ = match.jobs_for([f], q)
    assert {float(p.k) for p in pairs}.isdisjoint(f.test.k)
    f.test.bid[:] = 0.0
    for k, cp in zip(f.test.k, f.test.cp):
        q[f.day, 30, k, int(cp)] = (500, 510)
        q[f.day, 30, k, -int(cp)] = (80, 90)
    other, _, _ = match.jobs_for([f], q)
    for k in jobs:
        assert other[k][:3] == jobs[k][:3]
        for a, b in zip(other[k][3:], jobs[k][3:]):
            np.testing.assert_array_equal(a, b)


def test_no_synthetic_strict():
    real = dict(status="ok", pts=[2.0])
    par = dict(status="ok", pts=[3.0])
    route, cols = match.allocate(real, par, 1)
    assert route == "paires_disponibles" and np.isnan(cols[0]) and cols[-1] == [2.0]
    route, cols = match.allocate(dict(status="selection_infeasible"), par, 0)
    assert (
        route == "parite"
        and np.isnan(cols[0])
        and np.isnan(cols[1])
        and cols[-1] == [3.0]
    )
    route, cols = match.allocate(real, par, 0)
    assert route == "original" and cols[0] == cols[-1] == [2.0]
    with pytest.raises(ValueError):
        match.allocate(real, {"status": "missing_pair"}, 0)


def test_pair_minimum():
    assert match.calibrated(([],))["status"] == "less_than_three_pairs"
    assert match.calibrated(([0, 1],))["status"] == "less_than_three_pairs"


def test_supplement(tmp_path):
    f, q = example()
    _, _, missing = match.jobs_for([f], q)
    p = tmp_path / "legs.csv"
    extra = missing.drop(columns=["case"]).assign(bid=7, ask=8, source="test")
    for wrong in [
        extra.assign(k=96),
        extra.assign(k=100),
        extra.assign(bid=9),
        pd.concat([extra, extra]),
        extra.assign(source=None),
    ]:
        wrong.to_csv(p, index=False)
        with pytest.raises(ValueError):
            match.supplement(q, missing, p)
    extra.to_csv(p, index=False)
    match.supplement(q, missing, p)
    assert not match.visible(f, q)[1]


def test_bound():
    g = pd.DataFrame(
        dict(bid=[1.0, 1.0], ask=[1.0, 1.0], Dupire_v2=[2.0, 3.0], R=[4.0, np.nan])
    )
    r = scores3.bound("x", g, "R")
    assert r["v2_beats_any_completion"] and np.isclose(
        r["rmse_ref_floor"], 3 / np.sqrt(2)
    )
    g.loc[0, "R"] = 2.0
    r = scores3.bound("x", g, "R")
    assert not r["v2_beats_any_completion"] and np.isclose(
        r["missing_rmse_for_tie"], 2.0
    )


def test_paired_speed():
    rows = []
    for i, (a, b) in enumerate([(10, 5), (100, 200), (21, 7)]):
        for dev, t in [("cpu", a), ("cuda", b)]:
            fields = {k + "_s": t / 4 for k in pipeline.PHASES}
            rows.append(
                dict(pair=i, device=dev, wall_s=t, through_v2_s=t * 0.75, **fields)
            )
    result = report.speed(rows)
    assert result.iloc[0].paired_speedup_median == 2 and result.iloc[0].cuda_faster == 2
    with pytest.raises(ValueError):
        report.speed(rows[:-1])


def test_no_fallback():
    cpu = dict(cpu_implied=1, cpu_field=1, cpu_basis=1)
    gpu = dict(cuda_implied=1, cuda_field=1, cuda_basis=1, cpu_field=1)
    assert report.verify_calls({"count": gpu}, "cuda", "t") == 3
    assert report.verify_calls({"count": cpu}, "cpu", "t") == 3
    for counts in [
        cpu,
        dict(gpu, cuda_basis=0),
        dict(gpu, cpu_implied=3),
        dict(gpu, cpu_field=3),
    ]:
        with pytest.raises(ValueError):
            report.verify_calls({"count": counts}, "cuda", "t")


def test_bad_prices_no_ratio(tmp_path):
    rows = [dict(device=d, wall_s=1.0, archive_pass=True) for d in ["cpu", "cuda"]]
    assert not report.summary(tmp_path, rows, [], [dict(outside=1)], True)
    assert report.read(tmp_path / "resultat.json")["speedup"] is None
    assert not (tmp_path / "acceleration.csv").exists()


def test_no_reuse(tmp_path):
    with pytest.raises(FileExistsError):
        pipeline.execute(tmp_path, "cpu", 0, 1, True)


def test_frozen_terminal():
    assert (
        report.digest(ROOT / "origin" / "terminal.py")
        == "80cc148f51d04a54790995de5a77031097732b16e2bbeb1ecbfb009e2459ff3a"
    )
    f, ref = next((b, q) for b, q in paper() if b.case == "five_train_only")
    pairs = match.regimes.pairs(f, {})
    rec = match.calibrated((pairs, None, None, f.test.k, f.test.cp))
    assert rec["status"] == "ok"
    np.testing.assert_allclose(rec["pts"], ref.regime, atol=1e-5, rtol=0)


def test_temporal_original():
    from better_dupire.market import openings, DATA

    b = openings()["2026-10-07"]
    q = pd.read_csv(DATA / "later.csv", float_precision="round_trip")
    g = q[q.date == "2026-10-08"]
    k = np.unique(g.strike.to_numpy(float))
    model = episodes.time_filter(b, k)
    model.observe(float(g.forward_proxy.iloc[0]), 96 / 863)
    idx = 2 * np.searchsorted(k, g.strike.to_numpy()) + (g.side == "P").to_numpy()
    price = g.discount.iloc[0] * model.marks()[idx]
    np.testing.assert_allclose(price, g.regime_price, atol=1e-5, rtol=0)


def test_cpu_setup():
    args = SimpleNamespace(
        workers=8, repeat=1, gpu_id=0, first="cpu", devices="cpu", quiet=True
    )
    info = report.setup(args, {"cpu": "cpu"})
    assert info["version"] == "1.0.0" and info["full_bootstrap"] == 3000
    assert Engine().verify()["device"] == "cpu"


def test_argv_contains_device_and_no_cache(monkeypatch, tmp_path):
    events = []

    def record(cmd, **kw):
        events.append((cmd, kw))

    monkeypatch.setattr(pipeline.subprocess, "run", record)
    for phase in pipeline.PHASES:
        pipeline.child(phase, tmp_path / phase, "cuda", 2, 6, False)
    assert len(events) == 4
    for cmd, config in events:
        assert "--resume" not in cmd and cmd[cmd.index("--device") + 1] == "cuda"
        assert (
            cmd[cmd.index("--gpu-id") + 1] == "2"
            and cmd[cmd.index("--workers") + 1] == "6"
        )
        assert config["check"] and config["env"]["OMP_NUM_THREADS"] == "1"
    assert events[2][0][events[2][0].index("--source") + 1] == str(tmp_path)
    assert events[3][0][events[3][0].index("--study") + 1] == str(tmp_path / "v2")


def test_recovery_mock(monkeypatch, tmp_path):
    # No hardware performance is inferred by this scheduling test.
    import better_dupire as bd

    class Stub:
        def __init__(self, dev, gpu_id):
            self.dev = dev
            self.gpu = SimpleNamespace(close=lambda: None) if dev == "cuda" else None

        def verify(self):
            return {"device": self.dev}

    monkeypatch.setattr(bd, "Engine", Stub)
    monkeypatch.setattr(report, "setup", lambda a, hw: {"mock": True})
    seen = []

    def fake_exec(p, d, i, w, q):
        p.mkdir()
        seen.append(d)
        if len(seen) == 2:
            raise RuntimeError("test interruption")

    def fake_check(p, d, w, i):
        return dict(
            device=d,
            device_name=d,
            workers=w,
            wall_s=10.0,
            through_v2_s=9.0,
            native_calls=1,
            archive_pass=True,
            monthly=70974,
            **{k + "_s": 2.5 for k in pipeline.PHASES},
        ), []

    monkeypatch.setattr(pipeline, "execute", fake_exec)
    monkeypatch.setattr(report, "inspect_trial", fake_check)
    monkeypatch.setattr(report, "compare_files", lambda x, y: [dict(outside=0)])
    a = SimpleNamespace(
        workers=8,
        repeat=2,
        gpu_id=0,
        first="cpu",
        devices="both",
        quiet=True,
        out=tmp_path,
        resume=False,
    )
    with pytest.raises(RuntimeError, match="test interruption"):
        run.bench(a)
    a.resume = True
    assert run.bench(a) == 0 and seen == ["cpu", "cuda", "cuda", "cuda", "cpu"]
    assert (tmp_path / "01cu-2" / "validated.json").is_file()
    assert len(pd.read_csv(tmp_path / "temps.csv")) == 4
    assert report.read(tmp_path / "status.json")["state"] == "complete"


def test_changed_price_detected(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "FILES", {"sample.csv": (["k"], ["Dupire_v2"], 2)})
    a = tmp_path / "a"
    b = tmp_path / "b"
    df = pd.DataFrame(
        dict(k=[100, 101], bid=[1.0, 2.0], ask=[1.5, 2.5], Dupire_v2=[1.3, 2.2])
    )
    for p in (a, b):
        (p / "comparaison").mkdir(parents=True)
        df.to_csv(p / "comparaison" / "sample.csv", index=False)
    assert not report.compare_files(a, b)[0]["outside"]
    df.loc[1, "Dupire_v2"] += 0.001
    df.to_csv(b / "comparaison" / "sample.csv", index=False)
    assert report.compare_files(a, b)[0]["outside"] == 1
    df.loc[0, "k"] = 102
    df.to_csv(b / "comparaison" / "sample.csv", index=False)
    with pytest.raises(ValueError):
        report.compare_files(a, b)
