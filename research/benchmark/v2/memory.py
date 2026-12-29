"""Causal, low-dimensional smile updates. Only observed quotes of the current mask."""

from env2 import np
from scipy.linalg import cho_factor, cho_solve
from better_dupire.prior import features, moments


def profiles(case):
    # Market noise multiplier, idiosyncratic tilt, range multiplier, persistent tilt, curvature, persistence
    specs = (
        [(1.0, 0.0, 1.0), (1.75, 0.045, 0.7), (1.35, 0.02, 1.0), (2.6, 0.05, 0.65)]
        if case == "distributed"
        else [
            (1.0, 0.0, 1.0),
            (2.0, 0.035, 1.0),
            (3.5, 0.06, 1.0),
            (4.5, 0.09, 1.0),
            (2.5, 0.01, 1.0),
        ]
    )
    return [
        (*g, a, b, r)
        for g in specs
        for a, b in ((0.12, 0.0), (0.12, 0.09), (0.075, 0.035))
        for r in (0.0, 0.82, 0.97)
    ]


def update(o, t, target, prior, cfg, g):
    noise, tilt, scale = g
    x, _, h, s, atm = o
    z = np.log(x) / atm
    q = np.log(target) / atm
    mu, cov = moments(prior, atm, t)
    A = features(z)
    B = features(q)
    vega = np.exp(-0.5 * (-np.log(x) / s + 0.5 * s) ** 2) / np.sqrt(2 * np.pi)
    std = noise * cfg.noise * np.clip(h / np.maximum(s * vega, 1e-10), 0.0015, 0.35)

    def loads(v):
        return np.column_stack((np.tanh(v), 1 - 1 / np.hypot(1, v)))

    D = loads(z)
    E = loads(q)

    def kern(a, b, d):
        r = abs(a[:, None] - z) * np.sqrt(5) / (cfg.length * scale)
        return (
            0.035**2
            + b @ cov @ A.T
            + cfg.amplitude**2 * (1 + r + r * r / 3) * np.exp(-r)
            + tilt**2 * np.outer(d[:, 0], D[:, 0])
        )

    M = cho_factor(kern(z, A, D) + np.diag(std**2), check_finite=False)
    mat = cho_solve(
        M, np.column_stack((np.log(s / atm) - A @ mu, D)), check_finite=False
    )
    cond = kern(q, B, E) @ mat
    return B @ mu + cond[:, 0], E - cond[:, 1:], D.T @ mat


def filter_day(entries, prior, cfg, params, state):
    # entries are (observations, tenor, grid) by increasing tenor, same date and protocol.
    ret = [[] for _ in entries]
    cache = {}
    for ix, prof in enumerate(params):
        g = tuple(prof[:3])
        if g not in cache:
            cache[g] = [update(o, t, q, prior, cfg, g) for o, t, q in entries]
        a, b, r = prof[3:]
        sd = np.array([a, b])
        m, V = state.get(ix, (np.zeros(2), np.eye(2)))
        pred = r * m
        cov = r * r * V + (1 - r * r) * np.eye(2)
        info = sum(row[2] for row in cache[g])
        precision = np.linalg.inv(cov)
        V = np.linalg.inv(precision + info[:, 1:] * np.outer(sd, sd))
        m = V @ (precision @ pred + sd * info[:, 0])
        state[ix] = (m, V)
        for i, (level, coefs, _) in enumerate(cache[g]):
            ret[i].append(
                entries[i][0][-1]
                * np.exp(np.clip(level + coefs @ (sd * m), -0.7, 0.95))
            )
    return [np.column_stack(q) for q in ret]
