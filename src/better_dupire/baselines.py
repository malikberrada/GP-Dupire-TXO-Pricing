"""Independent slice benchmarks on the same visible information."""

import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.optimize import least_squares
from .model import black_otm


def predict(b, s):
    return b.intrinsic + b.d * b.f * black_otm(b.x, s)


def ssvi(obs, b):
    x, y, h, s, atm = obs

    def std(k, z):
        a = np.exp(z[0]) * atm
        rho = np.tanh(z[1])
        # b = sqrt(theta)*phi; both Gatheral-Jacquier butterfly conditions.
        beta = z[2] * min(2 / np.sqrt(1 + abs(rho)), 4 / (a * (1 + abs(rho))))
        v = beta * np.log(k) / a
        return a * np.sqrt(
            0.5 * (1 + rho * v + np.sqrt((v + rho) ** 2 + 1 - rho * rho))
        )

    def obj(z):
        return (black_otm(x, std(x, z)) - y) / np.maximum(h, 0.00004)

    z = least_squares(
        obj,
        [0, -0.42, 0.38],
        bounds=([-0.95, -3, 0.001], [0.95, 3, 0.999]),
        ftol=1e-9,
        xtol=1e-9,
        gtol=1e-9,
        max_nfev=120,
    ).x
    return predict(b, std(b.x, z))


def svi(obs, b):
    # Raw SVI (a minimum-variance parameter, b, rho, m, sigma).
    # Non-negative total variance. No butterfly guarantee for this reference.
    x, y, h, s, atm = obs

    def std(k, z):
        a, beta, rho, m, v = z
        l = np.log(k) / atm - m
        return atm * np.sqrt(
            a + beta * (rho * l + np.hypot(l, v) - v * np.sqrt(1 - rho**2))
        )

    def obj(z):
        return (black_otm(x, std(x, z)) - y) / np.maximum(h, 0.00004)

    z = least_squares(
        obj,
        [0.85, 0.42, -0.4, 0.0, 1.0],
        bounds=([0.02, 0.0001, -0.995, -3, 0.03], [4, 3, 0.995, 3, 6]),
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8,
        max_nfev=150,
    ).x
    return predict(b, std(b.x, z))


def andreasen_huge(obs, b):
    import QuantLib as ql

    x, _, _, s, _ = obs
    # Normalize to F=1, D=1. Flat zero curves with a fixed reference date.
    ref = ql.Date(2, 1, 2020)
    expiry = ref + round(b.t * 365)
    curve = ql.YieldTermStructureHandle(ql.FlatForward(ref, 0.0, ql.Actual365Fixed()))
    cal = ql.CalibrationSet()
    for k, v in zip(x, s / np.sqrt(b.t)):
        ot = ql.Option.Call if k >= 1 else ql.Option.Put
        opt = ql.VanillaOption(
            ql.PlainVanillaPayoff(ot, float(k)), ql.EuropeanExercise(expiry)
        )
        cal.push_back((opt, ql.SimpleQuote(float(v))))
    AH = ql.AndreasenHugeVolatilityInterpl
    candidates = []
    ref_prices = black_otm(x, s)
    for kind, mode in [
        (AH.CubicSpline, AH.CallPut),
        (AH.Linear, AH.CallPut),
        (AH.CubicSpline, AH.Call),
        (AH.PiecewiseConstant, AH.CallPut),
    ]:
        try:
            inter = AH(
                cal, ql.QuoteHandle(ql.SimpleQuote(1.0)), curve, curve, kind, mode, 500
            )

            def quotes(ks, cps):
                return np.array(
                    [
                        inter.optionPrice(
                            b.t, float(k), ql.Option.Call if cp == 1 else ql.Option.Put
                        )
                        for k, cp in zip(ks, cps)
                    ]
                )

            err = quotes(x, np.where(x < 1, -1, 1)) - ref_prices
            loss = float(np.sqrt(err @ err / len(err)) * b.d * b.f)
            pred = quotes(b.x, b.cp)
            if np.isfinite(loss) and np.isfinite(pred).all():
                candidates.append((loss, pred))
                if loss < 0.15:
                    break
        except RuntimeError:
            continue
    if not candidates:
        raise ArithmeticError("All Andreasen-Huge fits failed")
    return b.d * b.f * min(candidates, key=lambda a: a[0])[1]


def benchmarks(obs, b, ah=True):
    x, y, h, s, atm = obs
    interp = PchipInterpolator(np.log(x), s)
    ans = {
        "Black76": predict(b, atm),
        "PCHIP": predict(b, interp(np.log(np.clip(b.x, x[0], x[-1])))),
        "CubicIV": predict(
            b,
            CubicSpline(np.log(x), s, bc_type="natural")(
                np.log(np.clip(b.x, x[0], x[-1]))
            ),
        ),
        "SSVI": ssvi(obs, b),
        "SVI": svi(obs, b),
    }
    if ah:
        ans["AH"] = andreasen_huge(obs, b)
    if not all(np.isfinite(v).all() for v in ans.values()):
        raise ArithmeticError("Non-finite baseline")
    return ans


def empirical_svi(obs, b, prior):
    """Auxiliary reference with access to the same historical shape moments.

    Use the parametric SVI model on the observed tenors, with a penalty on
    log-vol departures from the historical mean at six standardized strikes.
    """
    from .prior import features, moments

    x, y, h, s, atm = obs
    mu, cov = moments(prior, atm, b.t)
    z = np.array([-3.0, -1.5, -0.75, 0.75, 1.5, 3.0])
    A = features(z)
    std_hist = np.maximum(0.015, np.sqrt(np.diag(A @ cov @ A.T)))

    def std(l, u):
        a, beta, r, m, v = u
        return atm * np.sqrt(
            a + beta * (r * (l - m) + np.hypot(l - m, v) - v * np.sqrt(1 - r**2))
        )

    def obj(u):
        market = (black_otm(x, std(np.log(x) / atm, u)) - y) / np.maximum(h, 0.00004)
        hist = (np.log(std(z, u) / atm) - A @ mu) / std_hist
        return np.concatenate([market, hist])

    result = least_squares(
        obj,
        [0.85, 0.42, -0.4, 0.0, 1.0],
        bounds=([0.02, 0.0001, -0.995, -3, 0.03], [4, 3, 0.995, 3, 6]),
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8,
        max_nfev=150,
    )
    return predict(b, std(np.log(b.x) / atm, result.x))
