"""Positive laws with a martingale mean, analytic local variance, calendar constraints."""

from dataclasses import dataclass
import json
import numpy as np
import quadprog
from scipy.special import ndtr
from .engine import Engine
from .prior import Config, posterior, observations, historic


def black_otm(x, s):
    x, s = np.asarray(x), np.asarray(s)
    cp = np.where(x < 1, -1.0, 1.0)
    d = -np.log(x) / s + s / 2
    return np.maximum(cp * (ndtr(cp * d) - x * ndtr(cp * (d - s))), 0)


def _input(x, cp):
    x, cp = np.broadcast_arrays(np.asarray(x, float), np.asarray(cp, float))
    if (x <= 0).any() or not np.isfinite(x).all() or not (np.abs(cp) == 1).all():
        raise ValueError("Positive strike and +/-1 signs required")
    return x, cp


@dataclass
class Slice:
    a: np.ndarray
    p: np.ndarray
    h: float
    f: float
    d: float
    t: float
    atm: float
    engine: Engine

    def __post_init__(self):
        self.p = np.asarray(self.p, float)
        self.a = np.asarray(self.a, float)
        if (
            self.a.shape != self.p.shape
            or self.a.ndim != 1
            or len(self.p) < 2
            or not np.isfinite([self.h, self.f, self.d, self.t, self.atm]).all()
            or min(self.h, self.f, self.d, self.t, self.atm) <= 0
            or not np.isfinite([self.a, self.p]).all()
            or np.min(self.p) < 0
            or np.min(self.a) <= 0
            or np.any(np.diff(self.a) <= 0)
            or max(abs(self.p.sum() - 1), abs(self.a @ self.p - 1)) > 1e-9
        ):
            raise ValueError("Invalid calibrated law")

    def price(self, k, cp=1):
        k, cp = _input(k, cp)
        x = k / self.f
        tv = (self.engine.basis(x, self.a, self.h) @ self.p).reshape(x.shape)
        return self.d * self.f * (tv + np.maximum(cp * (1 - x), 0))

    def raw_otm(self, x):
        x = np.asarray(x).reshape(-1, 1)
        return np.maximum(np.where(x < 1, x - self.a, self.a - x), 0) @ self.p

    def first_field(self, x, u):
        x, u = np.broadcast_arrays(x, u)
        c, g, b = self.engine.field(x, u, self.a, self.p, self.h)
        return c.reshape(x.shape), g.reshape(x.shape), b.reshape(x.shape)

    def local_vol(self, t, k):
        x = np.asarray(k) / self.f
        _, g, b = self.first_field(x, np.asarray(t) / self.t)
        v = self.h**2 + np.divide(
            2 * b, g, out=np.full_like(g, np.nan), where=g > 1e-24
        )
        return np.sqrt(np.maximum(0, v) / self.t)

    def record(self):
        return {k: getattr(self, k) for k in ("h", "f", "d", "t", "atm")} | dict(
            a=self.a.tolist(), p=self.p.tolist()
        )


def _project(b, obs, target, s, cfg, e, prev):
    atm = obs[-1]
    # Strike spacing is finer around the forward. Calendar dominance of
    # unsmoothed laws needs to be imposed only at the new law's knots.
    width = max(atm, prev.atm if prev else 0.0)
    grid = np.sinh(np.linspace(-2.55, 2.55, 75)) * 1.25
    a = np.exp(np.clip(grid * width, -5.0, 5.0))
    a = np.unique(a)
    if prev is not None:
        a[0] = min(a[0], prev.a[0])
        a[-1] = max(a[-1], prev.a[-1])
    h = max(cfg.kernel * atm, prev.h if prev else 0.0)
    B = e.basis(target, a, h) / atm
    y = black_otm(target, s) / atm
    # Fit quoted and interpolated prices. The ridge regularizes the inverse problem.
    w = 1 / np.maximum(0.065, np.exp(-0.5 * (np.log(target) / s) ** 2)) ** 0.40
    B = B * w[:, None]
    y = y * w
    n = len(a)
    delta = (a - 1) / atm
    C = np.column_stack([np.ones(n), delta, np.eye(n)])
    rhs = np.r_[1.0, 0.0, np.zeros(n)]
    if prev is not None:
        z = a[1:-1, None]
        A = np.maximum(np.where(z < 1, z - a, a - z), 0) / atm
        lb = prev.raw_otm(z) / atm
        take = lb > 1e-12
        C = np.column_stack([C, A[take].T])
        rhs = np.r_[rhs, lb[take]]
    H = B.T @ B
    H.flat[:: n + 1] += cfg.ridge
    p = quadprog.solve_qp(H, B.T @ y, C, rhs, meq=2)[0]
    if p.min() < -1e-8:
        raise ArithmeticError("Negative mass")
    p = np.maximum(p, 0)
    p /= p.sum()
    # Restore the exact mean after roundoff by transferring mass.
    diff = 1 - p @ a
    i = np.argmax(p)
    j = -1 if diff >= 0 else 0
    if i != j:
        m = diff / (a[j] - a[i])
        p[i] -= m
        p[j] += m
    sl = Slice(a, p, h, b.f, b.d, b.t, atm, e)
    if prev is not None and (sl.raw_otm(a) - prev.raw_otm(a)).min() < -1e-10:
        raise ArithmeticError("Calendar constraint violated")
    return sl


def fit(book, config=None, engine=None, prior=None, previous=None, obs=None):
    cfg = config or Config.selected(
        "sparse" if len(np.unique(book.k)) <= 5 else "distributed"
    )
    e = engine or Engine()
    if previous is not None and book.t <= previous.t:
        raise ValueError("Tenors must increase")
    prior = prior or historic()
    obs = observations(book, e) if obs is None else obs
    x, y, h, s, atm = obs
    grid = np.linspace(-5.0, 5.0, 101)
    target = np.r_[np.exp(grid * atm), x]
    smooth = posterior(obs, book.t, target, prior, cfg)
    return _project(book, obs, target, smooth, cfg, e, previous)


class Surface:
    """F(t) and D(t) interpolated log-linearly. No extrapolation beyond the last quote."""

    def __init__(self, slices, spot):
        self.slices = slices
        self.spot = float(spot)
        self.times = np.array([0.0] + [v.t for v in slices])
        if (
            not slices
            or not np.isfinite(spot)
            or spot <= 0
            or np.any(np.diff(self.times) <= 0)
        ):
            raise ValueError("Invalid spot or maturities")
        for l, r in zip(slices, slices[1:]):
            x = np.union1d(l.a, r.a)
            if l.h > r.h or (r.raw_otm(x) - l.raw_otm(x)).min() < -1e-10:
                raise ValueError("Invalid convex order")

    @classmethod
    def calibrate(cls, books, spot, config=None, engine=None, prior=None):
        e = engine or Engine()
        nodes = []
        for b in sorted(books, key=lambda b: b.t):
            nodes.append(fit(b, config, e, prior, nodes[-1] if nodes else None))
        return cls(nodes, spot)

    def carry(self, t):
        if not 0 < t <= self.times[-1]:
            raise ValueError("Maturity outside (0,last]")
        return tuple(
            float(np.exp(np.interp(t, self.times, np.log(a))))
            for a in [
                [self.spot] + [v.f for v in self.slices],
                [1.0] + [v.d for v in self.slices],
            ]
        )

    def _eval(self, t, x):
        idx = np.searchsorted(self.times[1:], t)
        r = self.slices[idx]
        if idx == 0:
            c, g, b = r.first_field(x, t / r.t)
            return c, g, (0.5 * r.h**2 * g + b) / r.t
        l = self.slices[idx - 1]
        dt = r.t - l.t
        alpha = (t - l.t) / dt
        speed = (r.h * r.h - l.h * l.h) / dt
        h = np.sqrt(l.h**2 + (t - l.t) * speed)

        def val(s):
            c, g, _ = r.engine.field(x, np.ones_like(x), s.a, s.p, h)
            return c.reshape(x.shape), g.reshape(x.shape)

        c0, g0 = val(l)
        c1, g1 = val(r)
        g = (1 - alpha) * g0 + alpha * g1
        return (1 - alpha) * c0 + alpha * c1, g, (c1 - c0) / dt + 0.5 * speed * g

    def price(self, t, k, cp=1):
        f, d = self.carry(t)
        k, cp = _input(k, cp)
        x = k / f
        return d * f * (self._eval(t, x)[0] + np.maximum(cp * (1 - x), 0))

    def local_vol(self, t, k):
        f, _ = self.carry(t)
        _, g, dt = self._eval(t, np.asarray(k, float) / f)
        v = np.divide(2 * dt, g, out=np.full_like(g, np.nan), where=g > 1e-24)
        return np.sqrt(np.maximum(v, 0))

    def save(self, path):
        from pathlib import Path

        Path(path).write_text(
            json.dumps(
                {"spot": self.spot, "slices": [s.record() for s in self.slices]},
                indent=2,
            )
        )

    @classmethod
    def load(cls, path, engine=None):
        from pathlib import Path

        d = json.loads(Path(path).read_text())
        e = engine or Engine()
        return cls([Slice(**s, engine=e) for s in d["slices"]], d["spot"])
