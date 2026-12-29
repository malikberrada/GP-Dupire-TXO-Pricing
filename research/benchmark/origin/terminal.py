"""One-period Regime law: relative-entropy calibration of normalized terminal atoms."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq, linprog
from scipy.special import ndtr, logsumexp

from .finite import Infeasible


def black_put(f, k, std):
    d1 = np.log(f / k) / std + std / 2.0
    return k * ndtr(-d1 + std) - f * ndtr(-d1)


def otm_boxes(pairs, discount, forward):
    k = np.array([float(p.k) for p in pairs]) / forward
    den = discount * forward
    cb, ca, pb, pa = (
        np.array([float(getattr(getattr(p, side), field)) for p in pairs]) / den
        for side, field in [("call", "bid"), ("call", "ask"), ("put", "bid"), ("put", "ask")]
    )
    # Convert both sides of each paired quote to a normalized put using parity.
    low, high = np.maximum(pb, cb + k - 1), np.minimum(pa, ca + k - 1)
    if np.any(low - high > 1e-11):
        raise Infeasible("Forward or discount outside the training parity region.")
    high = np.maximum(low, high)
    intrinsic = np.maximum(k - 1, 0)
    return k, low - intrinsic, high - intrinsic


def features(x, k):
    return np.where(
        k[:, None] < 1.0, np.maximum(k[:, None] - x, 0.0), np.maximum(x - k[:, None], 0.0)
    )


@dataclass
class TerminalLaw:
    atoms: np.ndarray
    probabilities: np.ndarray
    discount: float
    forward: float
    diagnostics: dict

    def prices(self, strikes):
        k = np.asarray(strikes, dtype=float)[:, None]
        atoms = self.forward * self.atoms
        c = self.discount * (np.maximum(atoms - k, 0) @ self.probabilities)
        p = self.discount * (np.maximum(k - atoms, 0) @ self.probabilities)
        return np.column_stack([c, p])


def prior_mass(atoms, reference_std, strike, option_mid, strength):
    """Two lognormal regimes. Stress shifts the conditional forward down and widens it."""
    w = np.array([0.80, 0.20])

    def components(scale):
        stress_forward = np.exp(-0.85 * strength * scale)
        means = np.array([(1.0 - w[1] * stress_forward) / w[0], stress_forward])
        return means, scale * np.array([1.0 / (1.0 + 0.22 * strength), 1.0 + 0.70 * strength])

    def price(scale):
        means, stds = components(scale)
        return float(w @ black_put(means, strike, stds) - max(strike - 1.0, 0.0) - option_mid)

    fitted_scale = brentq(price, reference_std / 10.0, reference_std * 6.0)
    means, stds = components(fitted_scale)
    boundaries = np.r_[0.0, (atoms[:-1] + atoms[1:]) / 2, np.inf]
    with np.errstate(divide="ignore"):
        z = (np.log(boundaries[:, None] / means) + stds**2 / 2) / stds
    # Use survival differences in the upper tail.
    mass = np.where(z[:-1] > 0, ndtr(-z[:-1]) - ndtr(-z[1:]), ndtr(z[1:]) - ndtr(z[:-1])) @ w
    mass = np.maximum(mass, 1e-150)
    return mass / mass.sum()


def entropy_projection(prior, a, target):
    """Damped Newton on the log-partition dual. Normalization is exact by construction."""
    centered = a - target[:, None]
    scale = np.sqrt((centered * centered) @ prior)
    centered = centered / np.maximum(scale[:, None], 1e-6)
    lp = np.log(prior)
    params = np.zeros(centered.shape[0])
    for _ in range(180):
        logits = lp + params @ centered
        norm = logsumexp(logits)
        weights = np.exp(logits - norm)
        grad = centered @ weights
        if np.max(np.abs(a @ weights - target)) < 3e-11:
            return weights
        demeaned = centered - grad[:, None]
        hessian = (demeaned * weights) @ demeaned.T
        step = np.linalg.lstsq(hessian, grad, rcond=1e-13)[0]
        direction = step @ centered
        slope = np.dot(step, grad)
        length = 1.0
        for _ in range(55):
            if logsumexp(logits - length * direction) <= norm - 0.001 * length * slope + 2e-15:
                break
            length *= 0.5
        params -= length * step
    raise ArithmeticError(
        f"Entropy projection did not converge: moment error {max(abs(a@weights-target))}"
    )


def fit_terminal(pairs, discount, forward, strength):
    if len(pairs) < 2 or min(discount, forward) <= 0 or strength < 0:
        raise ValueError("Two paired strikes, positive carry and nonnegative stress required.")
    k, low, high = otm_boxes(pairs, discount, forward)
    middle = (low + high) / 2
    atm = np.argmin(abs(k - 1.0))
    ref = brentq(
        lambda s: black_put(1.0, k[atm], s) - max(k[atm] - 1.0, 0.0) - middle[atm], 1e-6, 4.0
    )
    atoms = np.unique(
        np.r_[
            0.0,
            0.2,
            0.4,
            0.6,
            0.8,
            1.0,
            1.2,
            1.5,
            2.0,
            3.0,
            np.exp(ref * np.linspace(-12.0, 12.0, 601)),
            k,
        ]
    )
    prior = prior_mass(atoms, ref, k[atm], middle[atm], strength)
    g = features(atoms, k)
    half = np.maximum((high - low) / 2, 1e-12)
    n = len(atoms)
    # Find the least adjustment of paired midpoints necessary for a common law.
    # A small mass floor keeps the entropic target in the interior of the moment polytope.
    aeq = np.column_stack([np.array([np.ones(n), atoms - 1]), np.zeros(2)])
    aub = np.column_stack([np.vstack([g, -g]), -np.r_[half, half]])
    solution = linprog(
        np.r_[np.zeros(n), 1.0],
        A_eq=aeq,
        b_eq=[1.0, 0.0],
        A_ub=aub,
        b_ub=np.r_[middle, -middle],
        bounds=list(zip(1e-5 * prior, [None] * n)) + [(0, None)],
        method="highs",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    if not solution.success:
        raise ArithmeticError(solution.message)
    movement = solution.fun
    if movement > 1.0 + 1e-5:
        raise Infeasible(
            f"Common midpoint adjustment needs {movement:.6g} half-widths on this grid."
        )
    a = np.vstack([atoms - 1, g])
    target = np.r_[0.0, g @ solution.x[:-1]]
    weights = entropy_projection(prior, a, target)
    violation = max(0.0, np.max(low - g @ weights), np.max(g @ weights - high)) * discount * forward
    if violation > 2e-4 or abs(weights @ atoms - 1) > 1e-9:
        raise ArithmeticError("Terminal law outside quote or martingale tolerance.")
    diagnostics = dict(
        strength=float(strength),
        atoms=len(atoms),
        normalized_mean=float(weights @ atoms),
        min_midpoint_adjustment=float(movement),
        max_outside_points=float(violation),
        relative_entropy=float(np.sum(weights * np.log(np.maximum(weights, 1e-300) / prior))),
    )
    return TerminalLaw(atoms, weights, discount, forward, diagnostics)
