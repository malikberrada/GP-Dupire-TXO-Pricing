import numpy as np
import pytest
from better_dupire import (
    Engine,
    Slice,
    Surface,
    Transition,
    RegimeFilter,
    decompose,
    fit,
    Book,
)
from better_dupire.model import black_otm
from better_dupire.market import openings


def black_slice():
    # Exact Black case, all mass on the knot at 1.
    return Slice(
        np.array([0.9, 1.0, 1.1]),
        np.array([0.0, 1.0, 0.0]),
        0.05,
        100,
        1.0,
        9 / 365,
        0.05,
        Engine(),
    )


def test_cpu_abi():
    e = Engine()
    assert e.verify()["total_std_max"] < 1e-12
    with pytest.raises(ValueError):
        e.iv([1], [1, 1])
    with pytest.raises(ValueError):
        e.field([1], [1, 2], [1], [1], 0.1)
    assert np.isnan(e.iv([1], [1])[0])


def test_pde_constant_vol():
    s = black_slice()
    assert abs(s.local_vol(s.t, 100) - 0.05 / np.sqrt(s.t)) < 1e-12
    p = Transition(s, nodes=1001, steps_per_day=16)
    assert p.roundtrip()["max_abs"] < 0.001
    assert p.density(0, 4, 100, 100) > 0


def test_mixture_preserves_mean_and_prices():
    s = fit(openings()["2026-10-07"])
    l, r = decompose(s)
    strikes = np.arange(45000.0, 54001, 100)
    np.testing.assert_allclose(
        0.5 * (l.price(strikes) + r.price(strikes)), s.price(strikes), atol=1e-8
    )
    for sl in [s, l, r]:
        assert abs(sl.p @ sl.a - 1) < 1e-11
        assert sl.p.min() >= 0
        np.testing.assert_allclose(
            sl.price(strikes) - sl.price(strikes, -1),
            sl.d * (sl.f - strikes),
            atol=1e-8,
        )


def test_signal_likelihood():
    sl = fit(openings()["2026-10-07"])
    model = RegimeFilter(sl, nodes=301, steps_per_day=4)
    before = np.array([q.density(0, 1, sl.f, sl.f) for q in model.chains])
    x = model.observe(1, sl.f, signal_lr=3.0)
    np.testing.assert_allclose(x[1] / x[0], 3 * before[1] / before[0])
    with pytest.raises(ValueError):
        model.observe(1, sl.f)


def flat(t, vol=0.2):
    f = 100 * np.exp(0.02 * t)
    d = np.exp(-0.04 * t)
    k = np.linspace(85, 115, 21)
    p = black_otm(k / f, vol * np.sqrt(t)) * f * d
    return Book(f, d, t, k, np.sign(k - f), p * 0.9999, p * 1.0001)


def test_static_invariants_and_export(tmp_path):
    surface = Surface.calibrate([flat(0.15), flat(0.35), flat(0.55)], 100)
    x = np.linspace(0.84, 1.18, 200)
    old = np.maximum(1 - x, 0)
    for t in np.linspace(0.02, 0.55, 30):
        f, d = surface.carry(t)
        c = surface.price(t, x * f) / (d * f)
        assert min(c - old) > -2e-10
        assert np.diff(c).max() < 1e-11
        assert np.diff(c, n=2).min() > -1e-10
        old = c
    path = tmp_path / "s.json"
    surface.save(path)
    np.testing.assert_allclose(
        Surface.load(path).price(0.28, 102), surface.price(0.28, 102)
    )
    with pytest.raises(ValueError):
        surface.price(0.56, 100)
    with pytest.raises(ValueError):
        surface.price(0.4, -2)


@pytest.mark.parametrize("t", [0.075, 0.25])
def test_local_variance_matches_dupire(t):
    surface = Surface.calibrate([flat(0.15), flat(0.35)], 100)
    x = np.array([0.97, 1.0, 1.03])

    def c(t, x):
        f, d = surface.carry(t)
        return surface.price(t, f * x) / (f * d)

    dt = 1e-5
    dk = 1e-4
    gt = (c(t + dt, x) - c(t - dt, x)) / (2 * dt)
    gkk = (c(t, x + dk) + c(t, x - dk) - 2 * c(t, x)) / dk**2
    exact = surface.local_vol(t, surface.carry(t)[0] * x) ** 2
    np.testing.assert_allclose(exact, 2 * gt / (x * x * gkk), rtol=1.0e-5)


def test_conflicting_calendar():
    s = Surface.calibrate([flat(0.25, 0.32), flat(0.33, 0.12)], 100)
    a, b = s.slices
    grid = np.union1d(a.a, b.a)
    assert (b.raw_otm(grid) - a.raw_otm(grid)).min() > -1e-10
    assert b.h >= a.h


def test_invalid():
    with pytest.raises(ValueError):
        Engine("fake")
    with pytest.raises(ValueError):
        Book(100, 1, 0.5, [100], [1], [4], [2])
    with pytest.raises(ValueError):
        fit(flat(0.1).select([0, 1]))
