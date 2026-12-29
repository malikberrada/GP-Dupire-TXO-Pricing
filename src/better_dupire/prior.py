"""Historical cross-sectional prior, conditioned only on today's visible quotes."""

from dataclasses import dataclass, asdict
import json
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from .market import DATA


@dataclass(frozen=True)
class Config:
    noise: float = 0.45
    length: float = 0.55
    amplitude: float = 0.024
    kernel: float = 0.20
    ridge: float = 0.00015

    def to_dict(self):
        return asdict(self)

    @classmethod
    def selected(cls, case):
        return cls(**json.loads((DATA / "selected.json").read_text())[case])

    def __post_init__(self):
        if not all(np.isfinite(v) and v > 0 for v in asdict(self).values()):
            raise ValueError("Positive finite hyperparameters required")


def observations(b, e):
    # Consolidate both legs in normalized time value, without using hidden strikes.
    x, idx = np.unique(b.x, return_inverse=True)
    w = 1 / np.maximum(0.5, b.half) ** 2
    den = np.bincount(idx, weights=w)
    y = np.bincount(idx, weights=w * b.y) / den
    h = 1 / np.sqrt(den) / (b.f * b.d)
    s = e.iv(x, y)
    ok = np.isfinite(s) & (s > 0.001) & (s < 2.0)
    if ok.sum() < 3:
        raise ValueError("Need three distinct strikes with an implied volatility")
    x, y, h, s = [v[ok] for v in [x, y, h, s]]
    l = np.log(x)
    atm = float(np.interp(0.0, l, s))
    return x, y, h, s, atm


def features(z):
    # Varying left/right slopes and a saturating change in skew.
    r = np.hypot(1, z)
    return np.column_stack([z, r - 1, z * (1 - 1 / r), 1 - 1 / r])


def learn(books, e, progress=lambda it: it):
    rows = []
    for day, b in progress(books):
        if day >= 20230101:
            raise ValueError("Prior cutoff is 2022-12-31")
        x, y, h, s, atm = observations(b, e)
        z = np.log(x) / atm
        if z.min() > -1 or z.max() < 0.75 or not 0.04 < atm / np.sqrt(b.t) < 0.8:
            continue
        keep = (abs(z) <= 4) & (s / atm < 2.5) & (s / atm > 0.4)
        a = features(z[keep])
        coef = np.linalg.solve(
            a.T @ a + np.diag([0.008, 0.04, 0.05, 0.05]), a.T @ np.log(s[keep] / atm)
        )
        rows.append([day, b.t, atm / np.sqrt(b.t), *coef])
    rows = np.asarray(rows)
    if len(rows) < 100:
        raise ValueError("Insufficient training history")
    # Two observable regimes, plus two tenor groups. Soft probabilities at inference.
    bins = []
    for short in (False, True):
        for stress in (False, True):
            sub = rows[
                ((rows[:, 1] < 30 / 365) == short) & ((rows[:, 2] >= 0.20) == stress),
                3:,
            ]
            if len(sub) < 10:
                raise ValueError("Insufficient data per regime")
            sub = np.clip(sub, *np.quantile(sub, [0.025, 0.975], axis=0))
            bins.append(
                dict(n=len(sub), mu=sub.mean(0).tolist(), cov=np.cov(sub.T).tolist())
            )
    return dict(
        first=int(rows[:, 0].min()),
        last=int(rows[:, 0].max()),
        books=len(rows),
        groups=bins,
    )


def historic():
    return json.loads((DATA / "prior.json").read_text())


def moments(prior, atm, t):
    stress = 1 / (1 + np.exp(-np.clip((atm / np.sqrt(t) - 0.20) / 0.035, -50, 50)))
    short = 1 / (1 + np.exp(np.clip((t * 365 - 30) / 7, -50, 50)))
    w = np.outer([1 - short, short], [1 - stress, stress]).ravel()
    mus = np.array([r["mu"] for r in prior["groups"]])
    mu = w @ mus
    cov = np.einsum("i,ijk->jk", w, np.array([r["cov"] for r in prior["groups"]])) + (
        (mus - mu).T * w
    ) @ (mus - mu)
    return mu, cov


def posterior(obs, t, target, prior, cfg):
    x, y, h, s, atm = obs
    z = np.log(x) / atm
    zz = np.log(target) / atm
    mu, cov = moments(prior, atm, t)
    # Heteroskedastic errors from time-value half-spreads and Black vega.
    vega = np.exp(-0.5 * (-np.log(x) / s + 0.5 * s) ** 2) / np.sqrt(2 * np.pi)
    noise = cfg.noise * np.clip(h / np.maximum(s * vega, 1e-10), 0.0015, 0.35)

    def kernel(a, b):
        r = abs(a[:, None] - b) * np.sqrt(5) / cfg.length
        return (
            0.035**2
            + features(a) @ cov @ features(b).T
            + cfg.amplitude**2 * (1 + r + r * r / 3) * np.exp(-r)
        )

    K = kernel(z, z)
    L = cho_factor(K + np.diag(noise**2), check_finite=False)
    err = np.log(s / atm) - features(z) @ mu
    post = features(zz) @ mu + kernel(zz, z) @ cho_solve(L, err, check_finite=False)
    return atm * np.exp(np.clip(post, -0.7, 0.95))
