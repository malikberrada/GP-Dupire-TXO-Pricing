"""Local solver routines for the Windows fit exporter.

Only the training observations enter the calibration. No stored curve,
price table or cross-platform calibration is used as an input.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
from better_dupire.model import black_otm
from better_dupire.prior import features, moments
from scipy.interpolate import BSpline, make_interp_spline
from scipy.optimize import least_squares

SCHEMA = "BDR-1.0.0/windows-refit-v1"
MODELS = ("SSVI", "SVI", "SVI_hist", "AH")
N_GRID = 500


def book_key(source, case, day, b):
    # A tiny libm difference in exp(-rT) between platforms is harmless.
    data = np.asarray([b.f, round(b.d, 12), round(365 * b.t)], dtype="<f8")
    a = np.array([b.k, b.cp, b.bid, b.ask], dtype="<f8")
    sig = hashlib.sha256(data.tobytes() + a.tobytes()).hexdigest()
    return f"{source}/{case}/{int(day)}/{round(365 * b.t)}/{sig}"


def ssvi_std(k, z, atm):
    a = np.exp(z[0]) * atm
    rho = np.tanh(z[1])
    beta = z[2] * min(2 / np.sqrt(1 + abs(rho)), 4 / (a * (1 + abs(rho))))
    v = beta * np.log(k) / a
    return a * np.sqrt(0.5 * (1 + rho * v + np.sqrt((v + rho) ** 2 + 1 - rho * rho)))


def svi_std(l, z, atm):
    a, beta, r, m, v = z
    return atm * np.sqrt(
        a + beta * (r * (l - m) + np.hypot(l - m, v) - v * np.sqrt(1 - r**2))
    )


def parametric(obs, t, prior):
    x, y, h, _, atm = obs
    scale = np.maximum(h, 0.00004)

    def ss(z):
        return (black_otm(x, ssvi_std(x, z, atm)) - y) / scale

    def sv(z):
        return (black_otm(x, svi_std(np.log(x) / atm, z, atm)) - y) / scale

    mu, cov = moments(prior, atm, t)
    zhist = np.array([-3.0, -1.5, -0.75, 0.75, 1.5, 3.0])
    a = features(zhist)
    std_hist = np.maximum(0.015, np.sqrt(np.diag(a @ cov @ a.T)))

    def hist(z):
        hist_res = (np.log(svi_std(zhist, z, atm) / atm) - a @ mu) / std_hist
        return np.concatenate([sv(z), hist_res])

    def optimize(fun, x0, bounds, tol, n):
        res = least_squares(
            fun, x0, bounds=bounds, ftol=tol, xtol=tol, gtol=tol, max_nfev=n
        )
        if not np.isfinite(res.x).all():
            raise ArithmeticError("Non-finite parametric calibration")
        return res.x, res.status, res.nfev

    svi_args = (
        [0.85, 0.42, -0.4, 0.0, 1.0],
        ([0.02, 0.0001, -0.995, -3, 0.03], [4, 3, 0.995, 3, 6]),
        1e-8,
        150,
    )
    fits = [
        optimize(
            ss, [0, -0.42, 0.38], ([-0.95, -3, 0.001], [0.95, 3, 0.999]), 1e-9, 120
        ),
        optimize(sv, *svi_args),
        optimize(hist, *svi_args),
    ]
    return (
        np.concatenate([[atm], *[r[0] for r in fits]]),
        [r[1] for r in fits],
        [r[2] for r in fits],
    )


def mesh(left, right):
    import QuantLib as ql

    g = ql.Concentrating1dMesher(float(left), float(right), N_GRID, (0.0, 0.025))
    return np.array(g.locations())[1:-1]


def ah_state(obs, t, discount, forward):
    """Fit on visible strikes, then export the normalized call spline on its own mesh."""
    import QuantLib as ql

    x, _, _, s, _ = obs
    ref = ql.Date(2, 1, 2020)
    expiry = ref + round(t * 365)
    curve = ql.YieldTermStructureHandle(ql.FlatForward(ref, 0.0, ql.Actual365Fixed()))
    cal = ql.CalibrationSet()
    for k, v in zip(x, s / np.sqrt(t)):
        side = ql.Option.Call if k >= 1 else ql.Option.Put
        opt = ql.VanillaOption(
            ql.PlainVanillaPayoff(side, float(k)), ql.EuropeanExercise(expiry)
        )
        cal.push_back((opt, ql.SimpleQuote(float(v))))
    AH = ql.AndreasenHugeVolatilityInterpl
    methods = [
        (AH.CubicSpline, AH.CallPut),
        (AH.Linear, AH.CallPut),
        (AH.CubicSpline, AH.Call),
        (AH.PiecewiseConstant, AH.CallPut),
    ]
    goal = black_otm(x, s)
    candidates = []
    for idx, (kind, mode) in enumerate(methods):
        try:
            it = AH(
                cal,
                ql.QuoteHandle(ql.SimpleQuote(1.0)),
                curve,
                curve,
                kind,
                mode,
                N_GRID,
            )
            err = (
                np.array(
                    [
                        it.optionPrice(
                            t, float(k), ql.Option.Call if k >= 1 else ql.Option.Put
                        )
                        for k in x
                    ]
                )
                - goal
            )
            loss = float(np.sqrt(err @ err / len(err)) * discount * forward)
            if np.isfinite(loss):
                candidates.append((loss, idx, it))
                if loss < 0.15:
                    break
        except RuntimeError:
            continue
    if not candidates:
        raise ArithmeticError("No finite AH fit")
    loss, idx, it = min(candidates, key=lambda p: p[0])
    left, right = math.log(it.minStrike()), math.log(it.maxStrike())
    grid = mesh(left, right)
    values = [it.optionPrice(t, math.exp(k), ql.Option.Call) for k in grid]
    # Only natural cubic B-spline coefficients on the numerical grid are saved.
    # No exchange strike array, test quotes, test predictions or measured scores.
    spl = make_interp_spline(grid, values, k=3, bc_type="natural")
    return np.r_[left, right, spl.c], idx


def fit_one(obs, t, d, f, prior):
    params, status, nfev = parametric(obs, t, prior)
    curve, choice = ah_state(obs, t, d, f)
    return params, curve, status, nfev, choice


def reprice(k, cp, forward, discount, params, curve):
    """Evaluate a calibrated continuous smile at arbitrary strikes. No bid/ask input."""
    atm = params[0]
    k = np.asarray(k, dtype=float)
    x = k / forward
    cp = np.asarray(cp, dtype=float)
    if not (np.isfinite(x).all() and (x > 0).all() and (np.abs(cp) == 1).all()):
        raise ValueError("Invalid strike or side")
    intrinsic = discount * np.maximum(cp * (forward - k), 0.0)

    def price(std):
        return intrinsic + discount * forward * black_otm(x, std)

    lx = np.log(x)
    grid = mesh(*curve[:2])
    knots = np.r_[np.repeat(grid[0], 3), grid, np.repeat(grid[-1], 3)]
    call = BSpline(knots, curve[2:], 3, extrapolate=False)(
        np.clip(lx, grid[0], grid[-1])
    )
    return {
        "SSVI": price(ssvi_std(x, params[1:4], atm)),
        "SVI": price(svi_std(lx / atm, params[4:9], atm)),
        "SVI_hist": price(svi_std(lx / atm, params[9:14], atm)),
        "AH": discount * forward * np.where(cp < 0, call + x - 1.0, call),
    }
