"""Run with python -m pytest research/paired/test_jcf4.py -q."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base4 import (
    np,
    IX,
    Plan,
    eligible,
    paired_data,
    panels,
    read,
    distance,
    fingerprint,
    direct_job,
)
import routes4 as R
from stats4 import draw
from check4 import intervals
from source4 import Bundle
from paired_cli import cached
import pytest


@pytest.fixture(scope="module")
def dataset():
    df, plans, truth = panels()
    chain, path = paired_data(df)
    return plans, chain, path, truth


def test_original_code():
    assert len(fingerprint()) == 64


def test_initial_masks(dataset):
    plans, chain, track, m = dataset
    assert len(plans) == 1312 and len(m) == 70974 and not m.duplicated(IX).any()
    assert not any(set(z.k) & set(z.visible) for z in plans.values())
    assert m.groupby("case").size().tolist() == [32674, 38300]


def test_maximum_same_day(dataset):
    plans, chain, _, _ = dataset
    too_small = [z for z in plans.values() if len(eligible(z, chain, z.date)) < 3]
    assert len(too_small) == 20 and sum(len(z.k) for z in too_small) == 953
    assert len(chain.get((20261106, 20270120), {})) == 0


def test_no_future(dataset):
    plans, chain, _, _ = dataset
    z = plans[("sparse", 20260529, 82)]
    with pytest.raises(ValueError):
        eligible(z, chain, 20260601)


def test_quote_isolation(dataset):
    plans, chain, _, _ = dataset
    z = plans[("sparse", 20260529, 82)]
    old = eligible(z, chain, z.date)
    k = (z.date, z.expiry)
    poisoned = dict(chain)
    poisoned[k] = dict(chain[k])
    for strike in z.k:
        poisoned[k][strike] = (1.0, 9.0e6, 2.0, 9.0e6)
    assert eligible(z, poisoned, z.date) == old


def test_earlier_mask(dataset):
    plans, chain, track, _ = dataset
    z = plans[("sparse", 20260529, 82)]
    _, hist = R.matching(z, chain, track, plans)
    for day, F, row, steps in hist:
        old = plans.get((z.case, day, distance(z.expiry, day)))
        if old:
            assert not set(row) & set(old.k)
        assert day < z.date and steps[-1][0] == z.date


def test_zero_book_filtered(dataset):
    plans, chain, track, _ = dataset
    z = plans[("distributed", 20261106, 75)]
    store, h = R.matching(z, chain, track, plans)
    assert not store
    r = R.extend(z, store, h, direct_job(z, store))
    s = r["parts"][0]
    assert s["route"] == "temporal" and s["start"] < z.date
    assert len(s["pts"]) == len(z.k) and abs(sum(s["posterior"]) - 1) < 1e-10
    assert s["parity_error"] < 1e-5


def test_original_loo_unchanged(dataset):
    plans, chain, track, _ = dataset
    z = plans[("sparse", 20260902, 14)]
    store, h = R.matching(z, chain, track, plans)
    first = direct_job(z, store)
    assert first["status"] == "selection_infeasible"
    row = R.extend(z, store, h, first)
    assert len(row["cv_failed"]) >= 5 and row["parts"][0]["route"] != "strict"


def test_split_each_leg_is_blind(dataset):
    plans, chain, track, _ = dataset
    z = plans[("sparse", 20260529, 82)]
    s, h = R.matching(z, chain, track, plans)
    row = R.extend(z, s, h, direct_job(z, s))
    assert len(row["parts"]) >= 2
    ids = []
    for part in row["parts"]:
        assert not set(np.array(z.k)[part["idx"]]) & set(part["strikes"])
        ids += part["idx"]
    assert sorted(ids) == list(range(113))


def test_grid_order_invariant():
    d = {k: (10, 12, 11, 13) for k in [108, 105, 99, 100, 101, 98]}
    assert list(R.grids(d, 100, 5)) == list(
        R.grids(dict(reversed(list(d.items()))), 100, 5)
    )


def test_bootstrap():
    s = np.random.default_rng(76).uniform(0.01, 3.0, (71, 2))
    assert np.allclose(draw(s, 20), intervals(s, 20), rtol=0, atol=1.0e-9)


def test_quote_checksum(tmp_path):
    from base4 import dump

    row = cached(tmp_path, "alpha", "k", lambda: {"a": 1}, (), "digest")
    assert cached(tmp_path, "alpha", "k", lambda: None, (), "digest") == row
    path = tmp_path / "cache" / "alpha" / "k.json"
    data = read(path)
    data["value"]["a"] += 1
    dump(path, data)
    with pytest.raises(ValueError):
        cached(tmp_path, "alpha", "k", lambda: None, (), "digest")


def test_wrong_session(tmp_path):
    cached(tmp_path, "x", "session", lambda: 1, (), "v1")
    with pytest.raises(ValueError):
        cached(tmp_path, "x", "session", lambda: 1, (), "v2")


def test_missing_bundle(tmp_path):
    with pytest.raises(ValueError):
        Bundle(tmp_path)


def test_at_least_three_pairs():
    assert (
        direct_job(
            Plan("sparse", 20261106, 75, 20270120, (1.0, 2.0), (4.0,), (-1,), 4.0), {}
        )["status"]
        == "less_than_three_pairs"
    )
