"""Re-estimate both raw SVI controls in exactly their original coordinates."""

import numpy as np
from scipy.optimize import least_squares, minimize
from better_dupire.prior import features, moments
from better_dupire.model import black_otm

LOW = np.array([0.02, 0.0001, -0.995, -3.0, 0.03])
HIGH = np.array([4.0, 3.0, 0.995, 3.0, 6.0])
STARTS = [
    [0.85, 0.42, -0.4, 0.0, 1.0],
    [0.93, 0.18, -0.7, 0.25, 0.3],
    [0.62, 0.75, 0.12, -0.65, 2.1],
]


def variance(l, z):
    a, b, r, m, s = z
    d = l - m
    w = np.hypot(d, s)
    u = np.sqrt(1 - r * r)
    q = r * d + w - s * u
    v = a + b * q
    dv = np.array(
        [np.ones_like(l), q, b * (d + s * r / u), -b * (r + d / w), b * (s / w - u)]
    ).T
    return v, dv


def make_obj(obs, t, prior, hist=False, penalty=None):
    x, y, h, _, atm = obs
    k = np.log(x)
    scale = np.maximum(h, 0.00004)
    prev = None
    past = None
    l = k / atm
    if hist:
        zhist = np.array([-3.0, -1.5, -0.75, 0.75, 1.5, 3.0])
        A = features(zhist)
        mu, cov = moments(prior, atm, t)
        expected = A @ mu
        std = np.maximum(0.015, np.sqrt(np.diag(A @ cov @ A.T)))
        l = np.r_[l, zhist]
        if penalty is not None:
            # Joint prior on wing log-total standard deviations, with model error floor.
            weight, floor = penalty
            M = A @ cov @ A.T + np.eye(len(A)) * floor**2
            whitener = weight * np.linalg.solve(np.linalg.cholesky(M), np.eye(len(A)))

    def both(z):
        nonlocal past, prev
        if prev is not None and np.array_equal(z, prev):
            return past
        v, dv = variance(l, z)
        n = len(x)
        s = atm * np.sqrt(v[:n])
        res = (black_otm(x, s) - y) / scale
        vega = np.exp(-0.5 * (-k / s + 0.5 * s) ** 2) / np.sqrt(2 * np.pi)
        dr = vega * s / (2 * v[:n] * scale)
        if hist:
            res = np.r_[res, (0.5 * np.log(v[n:]) - expected) / std]
            dr = np.r_[dr, 0.5 / (std * v[n:])]
        J = dr[:, None] * dv
        if hist and penalty is not None:
            res[n:] = whitener @ (0.5 * np.log(v[n:]) - expected)
            J[n:] = whitener @ (0.5 * dv[n:] / v[n:, None])
        prev = z.copy()
        past = res, J
        return past

    return both


def objective(both, z):
    r, j = both(z)
    return 0.5 * (r @ r), j.T @ r


def fit_svi(obs, t, prior, hist=False, old=None, penalty=None):
    both = make_obj(obs, t, prior, hist, penalty)

    def fun(x):
        return both(x)[0]

    def jac(x):
        return both(x)[1]

    def fg(x):
        return objective(both, x)

    def run(x, budget, scale="jac"):
        return least_squares(
            fun,
            x,
            jac=jac,
            bounds=(LOW, HIGH),
            x_scale=scale,
            ftol=1e-11,
            xtol=1e-11,
            gtol=1e-10,
            max_nfev=budget,
        )

    starts = ([np.clip(old, LOW, HIGH)] if old is not None else []) + STARTS
    candidates = []
    for i, x0 in enumerate(starts):
        r = run(x0, 800)
        candidates.append((i, r))
    exhausted = sum(int(r.status == 0) for _, r in candidates)
    used = sum(int(r.nfev) for _, r in candidates)
    which, best = min(candidates, key=lambda a: (a[1].cost, not a[1].success))
    if not best.success:
        for budget in (4000, 16000):
            z = best.x
            lb = minimize(
                fg,
                z,
                jac=True,
                method="L-BFGS-B",
                bounds=list(zip(LOW, HIGH)),
                options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 2000, "maxls": 50},
            )
            used += int(lb.nfev)
            rr = run(lb.x if lb.fun < best.cost else z, budget, 1.0)
            used += int(rr.nfev)
            if rr.cost <= best.cost + 1.0e-12:
                best = rr
            if best.success:
                break
    if not best.success:
        # Keep a failure visible even if an inferior start reports success.
        exhausted += 1
    r, J = both(best.x)
    grad = J.T @ r
    free_grad = grad.copy()
    free_grad[(best.x <= LOW + 1e-7) & (grad >= 0)] = 0.0
    free_grad[(best.x >= HIGH - 1e-7) & (grad <= 0)] = 0.0
    stationarity = np.max(
        np.abs(free_grad) / np.maximum(1, np.linalg.norm(J, axis=0))
    ) / max(1, np.linalg.norm(r))
    z = best.x
    info = dict(
        status=int(best.status),
        success=bool(best.success),
        nfev=used,
        starts=len(starts),
        exhausted_starts=exhausted,
        selected=int(which),
        cost=float(best.cost),
        optimality=float(best.optimality),
        scaled_gradient=float(stationarity),
        on_bound=int(np.sum(np.minimum(z - LOW, HIGH - z) < 1e-7)),
        cond=float(min(np.linalg.cond(J), 1e30)),
        params=z.tolist(),
    )
    if old is not None:
        info["old_cost"] = float(fg(old)[0])
    return info


def prices(obs, x, params):
    return black_otm(x, obs[-1] * np.sqrt(variance(np.log(x) / obs[-1], params)[0]))


def job_svi(args):
    obs, t, prior, old = args
    return {
        label: fit_svi(
            obs, t, prior, bool(i), None if old is None else old[4 + i * 5 : 9 + i * 5]
        )
        for i, label in enumerate(("SVI_plus", "SVI_hist_plus"))
    }
