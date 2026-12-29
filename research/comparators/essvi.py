"""Joint eSSVI at observed dates using sufficient conditions, in theta, psi, chi=rho*psi."""

import math
import numpy as np
from scipy.optimize import least_squares
from better_dupire.model import black_otm


def decode(z, atm2):
    rows = []
    t = p = h = 0.0
    for (a, r, f), level in zip(np.reshape(z, (-1, 3)), atm2, strict=True):
        # Positive forward ATM-variance increment. Bound increments in both wings.
        th = t + level * math.exp(a)
        cap = p * (th - t) / t if t else math.inf
        for sign in (1, -1):
            u = 1.0 + sign * r
            w = p + sign * h
            # (psi+b)(wing+u*b) <= 4 theta, wing+u*b < 4
            lin = w + p * u
            gap = max(4 * th - p * w, 0.0)
            cap = min(
                cap, (4.0 - w) / u, 2 * gap / (lin + math.sqrt(lin * lin + 4 * u * gap))
            )
        if cap <= 0:
            raise ArithmeticError("Invalid eSSVI increment")
        step = f * cap
        p += step
        h += step * r
        t = th
        rows.append((t, p, h))
    return rows


def std(x, params):
    t, p, h = params
    k = np.log(x)
    return np.sqrt(
        0.5 * (t + h * k + np.hypot(p * k + t * h / p, t * np.sqrt(1 - (h / p) ** 2)))
    )


def margins(rows):
    res = []
    t0 = p0 = h0 = 0.0
    for t, p, h in rows:
        res.extend(
            [t - t0, p - p0 - abs(h - h0), 4.0 - p - abs(h), 4 * t - p * (p + abs(h))]
        )
        if t0:
            res.append(t * p0 - t0 * p)
        t0, p0, h0 = t, p, h
    return np.array(res)


def fit(observations):
    atm2 = np.square([a[-1] for a in observations])
    m = len(atm2)
    increments = np.clip(np.diff(np.r_[0, atm2]) / atm2, 0.005, 1)

    def residual(z):
        rows = decode(z, atm2)
        return np.concatenate(
            [
                (black_otm(x, std(x, par)) - y) / np.maximum(h, 0.00004)
                for par, (x, y, h, _, _) in zip(rows, observations)
            ]
        )

    starts = [(-0.45, 0.35), (0.15, 0.58)]
    fits = []
    for r, v in starts:
        start = np.column_stack(
            (np.log(increments), np.full(m, r), np.full(m, v))
        ).ravel()
        fits.append(
            least_squares(
                residual,
                start,
                bounds=(
                    np.tile([-10.0, -0.999, 1.0e-5], m),
                    np.tile([2.0, 0.999, 0.99999], m),
                ),
                ftol=1.0e-9,
                xtol=1.0e-9,
                gtol=1.0e-9,
                max_nfev=350,
            )
        )
    best = min(fits, key=lambda x: x.cost)
    rows = decode(best.x, atm2)
    slack = margins(rows).min()
    if slack < -1.0e-12:
        raise ArithmeticError("eSSVI calendar/butterfly inequality")
    return [
        dict(
            params=pars,
            status=int(best.status),
            min_margin=slack,
            cost=best.cost,
            nfev=int(best.nfev),
        )
        for pars in rows
    ]


def test_day(job):
    from sanos import surface

    obs, profile = job
    return {
        "eSSVI": fit(obs),
        "SANOS": surface(obs, *profile),
        "SANOS_box": surface(obs, 0.25, "box"),
    }
