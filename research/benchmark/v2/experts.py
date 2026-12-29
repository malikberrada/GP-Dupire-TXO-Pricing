"""Cross-sectional pricing features from visible quotes only."""

from env2 import np
from better_dupire.prior import features, moments
from scipy.linalg import cho_factor, cho_solve
from itertools import product
import quadprog


# fixed grid; entries are (relative noise, power of spread, tilt variance, mean multiplier, short-range multiplier)
def config_grid(case):
    if case == "distributed":
        spec = list(
            product(
                (0.32, 0.85, 1.8),
                (0.0, 0.5, 1.0),
                (0.0, 0.085, 0.18),
                (0.75, 1.0),
                (0.48, 1.0, 1.7),
            )
        )
    else:
        spec = list(
            product(
                (0.8, 1.6, 2.4, 4.0),
                (0.5, 1.0),
                (0.0, 0.07, 0.13, 0.21),
                (0.55, 0.8, 1.0),
                (1.0,),
            )
        )
    return [(1.0, 1.0, 0.0, 1.0, 1.0)] + [
        r for r in spec if r != (1.0, 1.0, 0.0, 1.0, 1.0)
    ]


def basis(o, t, target, prior, cfg, spec):
    # Same reference configuration as the initial GP, using several observation-noise models.
    x, _, h, s, atm = o
    z = np.log(x) / atm
    q = np.log(target) / atm
    mu, cov = moments(prior, atm, t)
    A = features(z)
    B = features(q)
    residual = np.log(s / atm)
    pm = A @ mu
    qm = B @ mu
    vol = np.exp(-0.5 * (-np.log(x) / s + 0.5 * s) ** 2) / np.sqrt(2 * np.pi)
    err = np.clip(h / np.maximum(s * vol, 1e-10), 0.0015, 0.35)
    # temper dispersion around a common within-book spread, leaving vega dependence intact
    common = np.clip(np.median(h) / np.maximum(s * vol, 1e-10), 0.0015, 0.35)
    C = np.vstack((A, B))
    k0 = 0.035**2 + C @ cov @ A.T
    dist = abs(np.r_[z, q][:, None] - z) * np.sqrt(5) / cfg.length
    skew = np.outer(np.tanh(np.r_[z, q]), np.tanh(z))
    kernels = {}
    n = len(z)

    def member(noise, power, tilt, amp, scale):
        kk = (tilt, scale)
        if kk not in kernels:
            r = dist / scale
            kernels[kk] = (
                k0
                + tilt**2 * skew
                + cfg.amplitude**2 * (1 + r + r * r / 3) * np.exp(-r)
            )
        k = kernels[kk]
        std = cfg.noise * noise * (err**power) * (common ** (1 - power))
        L = cho_factor(k[:n] + np.diag(std**2), check_finite=False)
        weights = cho_solve(L, residual - amp * pm, check_finite=False)
        return amp * qm + k[n:] @ weights

    mat = np.column_stack([member(*r) for r in spec])
    return atm * np.exp(np.clip(mat, -0.7, 0.95))


def simplex(errors, ridge):
    # price MSE plus ridge towards the standard GP, under simplex constraints
    n = errors.shape[1]
    G = errors.T @ errors / len(errors)
    unit = max(G[0, 0], 1e-10)
    H = G / unit + ridge * np.eye(n)
    b = np.zeros(n)
    b[0] = ridge
    w = quadprog.solve_qp(
        H, b, np.column_stack([np.ones(n), np.eye(n)]), np.r_[1.0, np.zeros(n)], meq=1
    )[0]
    w = np.maximum(w, 0)
    w[w < 1e-7] = 0
    return w / w.sum()
