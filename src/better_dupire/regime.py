"""Two conditional local diffusions, a forward density filter, and a public likelihood."""

from dataclasses import replace
import numpy as np
from scipy.special import expit, logsumexp
from scipy.optimize import root


def decompose(sl, strength=2.5):
    """Equal prior probabilities. The unconditional terminal law is unchanged."""
    if not 0 <= strength <= 10:
        raise ValueError("Split strength must be in [0,10]")
    z = (sl.a - 1) / sl.atm

    def weight(v):
        return expit(v[0] + v[1] * z + strength * abs(z))

    def moment(v):
        q = sl.p * weight(v)
        return np.array([q.sum() - 0.5, q @ z])

    v = root(moment, [-strength * 0.7, 0], tol=1e-11).x
    if np.max(abs(moment(v))) > 1e-10:
        raise ArithmeticError("Cannot balance regimes")
    q = weight(v)
    return [replace(sl, p=2 * sl.p * r) for r in [1 - q, q]]


class Transition:
    """Forward call PDE on a uniform strike grid indexed by elapsed calendar days."""

    def __init__(self, sl, nodes=1001, steps_per_day=16, width=None, progress=None):
        self.sl = sl
        self.days = round(sl.t * 365)
        if self.days < 1 or abs(sl.t * 365 - self.days) > 1e-6:
            raise ValueError("Integral ACT/365 days required")
        if nodes < 101 or nodes % 2 != 1 or steps_per_day < 2:
            raise ValueError("Odd nodes >=101, steps/day >=2")
        self.steps = steps_per_day
        width = min(0.88, max(0.32, 9 * sl.atm)) if width is None else width
        if not 0 < width < 1:
            raise ValueError("width must be in (0,1)")
        self.x = np.linspace(1 - width, 1 + width, nodes)
        self.dx = self.x[1] - self.x[0]
        k = self.x[1:-1]
        self.extended = 0
        count = self.days * steps_per_day
        self.r = np.empty((count, len(k)))
        # Chunk time rows to limit host/GPU peak memory.
        for j in range(0, count, 32):
            end = min(j + 32, count)
            u = (np.arange(j, end) + 0.5) / count
            _, g, b = sl.first_field(k[None, :], u[:, None])
            ok = (g > 1e-13) & (b >= -1e-12)
            v = sl.h**2 + 2 * np.maximum(b, 0) / np.maximum(g, 1e-13)
            for i in range(len(u)):
                if not ok[i].any():
                    raise ArithmeticError("No resolved density in PDE")
                if not ok[i].all():
                    self.extended += int((~ok[i]).sum())
                    v[i] = np.interp(k, k[ok[i]], v[i, ok[i]])
            self.r[j:end] = 0.5 * v * k * k / (count * self.dx**2)
            if progress:
                progress(end - j)

    def solve(self, begin, end, forward):
        if not 0 <= begin < end <= self.days:
            raise ValueError("Invalid propagation window")
        spot = forward / self.sl.f
        if not self.x[2] < spot < self.x[-3]:
            raise ValueError("Initial condition outside PDE grid")
        return self.sl.engine.propagate(
            self.r[begin * self.steps : end * self.steps], np.maximum(spot - self.x, 0)
        )

    def density(self, begin, end, old, new):
        y = self.solve(begin, end, old)
        z = new / self.sl.f
        if not self.x[2] < z < self.x[-3]:
            raise ValueError("Observation outside PDE grid")
        return max(
            1e-30, float(np.interp(z, self.x[1:-1], np.diff(y, n=2)) / self.dx**2)
        )

    def price(self, elapsed, forward, discount, k, cp):
        strike = np.asarray(k, float) / self.sl.f
        if (strike <= self.x[0]).any() or (strike >= self.x[-1]).any():
            raise ValueError("Increase PDE width")
        curve = self.solve(elapsed, self.days, forward)
        call = np.interp(strike, self.x, curve)
        return (
            self.sl.f
            * discount
            * (call - np.where(np.asarray(cp) == -1, forward / self.sl.f - strike, 0))
        )

    def roundtrip(self):
        x = self.x[np.abs(self.x - 1) <= min(0.2, 3 * self.sl.atm)]
        s = self.sl
        y = self.price(0, s.f, s.d, x * s.f, 1)
        diff = y - s.price(x * s.f)
        return dict(
            rmse=float(np.mean(diff * diff) ** 0.5),
            max_abs=float(abs(diff).max()),
            tail_extensions=self.extended,
            cells=int(self.r.size),
        )


class RegimeFilter:
    def __init__(self, sl, strength=2.5, **pde):
        self.chains = [Transition(d, **pde) for d in decompose(sl, strength)]
        self.day = 0
        self.forward = sl.f
        self.logp = np.log([0.5, 0.5])

    @property
    def weights(self):
        return np.exp(self.logp)

    def observe(self, day, forward, signal_lr=1.0):
        """Likelihood ratio P(signal|stress) / P(signal|calm), conditional on forwards."""
        if not np.isfinite([forward, signal_lr]).all() or min(signal_lr, forward) <= 0:
            raise ValueError("Positive LR and forward required")
        if not self.day < day < self.chains[0].days:
            raise ValueError("Strictly increasing pre-expiry day required")
        v = self.logp + np.log(
            [q.density(self.day, day, self.forward, forward) for q in self.chains]
        )
        v[1] += np.log(signal_lr)
        self.logp = v - logsumexp(v)
        self.day, self.forward = day, forward
        return self.weights

    def price(self, discount, k, cp=1):
        return sum(
            w * q.price(self.day, self.forward, discount, k, cp)
            for w, q in zip(self.weights, self.chains)
        )
