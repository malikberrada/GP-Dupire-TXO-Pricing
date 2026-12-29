"""Common quotes, carry, information clock and test set. No target prices enter these functions."""

import numpy as np
from base4 import original_pairs, book, distance, require
from better_dupire.prior import observations
from better_dupire import Engine
import blend


def conditional(sl, t0, fw, D, k, cp, scale):
    """Crank-Nicolson in normalized strike over the remaining interval. Native FP64 engine."""
    nx = 600 * scale + 1
    nt = 180 * scale
    width = max(0.36, min(0.93, 8 * sl.atm))
    x = np.linspace(1 - width, 1 + width, nx)
    require(
        0 < t0 < 1
        and x[2] < fw / sl.f < x[-3]
        and np.all((x[1] < k / sl.f) & (k / sl.f < x[-2])),
        "Grille insuffisante",
    )
    h = (1 - t0) / nt
    inside = x[1:-1]
    r = np.empty((nt, nx - 2))
    for j in range(0, nt, 32):
        u = t0 + (np.arange(j, min(j + 32, nt)) + 0.5) * h
        _, g, b = sl.first_field(inside[None, :], u[:, None])
        good = (g > 1.0e-13) & (b >= -1.0e-12)
        vv = sl.h**2 + 2 * np.maximum(b, 0) / np.maximum(g, 1.0e-13)
        for i, ok in enumerate(good):
            require(ok.any(), "Densité non résolue")
            if not ok.all():
                vv[i] = np.interp(inside, inside[ok], vv[i, ok])
        r[j : j + len(u)] = 0.5 * h * vv * inside**2 / (x[1] - x[0]) ** 2
    curve = sl.engine.propagate(r, np.maximum(fw / sl.f - x, 0.0))
    price = np.interp(k / sl.f, x, curve)
    return sl.f * D * (price - np.where(cp < 0, (fw - k) / sl.f, 0.0))


def match_inputs(z, part, cfg, engine, fine):
    source = dict(zip(part["strikes"], part["legs"], strict=True))
    q = original_pairs(source, part["strikes"])
    dt = distance(z.expiry, part["start"])
    lag = distance(z.date, part["start"])
    b = book(q, part["d"], part["f"], (dt - 1 / 96) / 365 if lag else dt / 365)
    o = observations(b, engine)
    require(
        len(o[0]) == len(q), "Toutes les paires doivent avoir une volatilité inversible"
    )
    sl = blend.fit_day([b], [o], cfg["v2"][z.case]["all"], cfg["prior"], engine, {})[0][
        0
    ]
    k, cp = z.target()
    ix = part["idx"]
    if lag:
        args = (
            sl,
            part["elapsed"],
            part["forecast_f"],
            part["forecast_d"],
            k[ix],
            cp[ix],
        )
        pred = conditional(*args, scale=fine)
        low = conditional(*args, scale=fine // 2)
    else:
        pred = sl.price(k[ix], cp[ix])
        low = pred
    require(np.isfinite(pred).all() and np.isfinite(low).all(), "EDP")
    return dict(matched=pred.tolist(), coarse=low.tolist(), iv_points=len(o[0]))


def cpu_match(z, part, cfg, fine):
    return match_inputs(z, part, cfg, Engine("cpu"), fine)
