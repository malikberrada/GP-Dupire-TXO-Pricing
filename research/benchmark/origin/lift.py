"""Lift a fitted terminal law to a forward martingale with observable interim signals."""

import numpy as np
from scipy.optimize import linprog


def lift(law, evaluation_strike, informativeness=0.5, regime_strength=0.8):
    """Return joint path masses. Each pair of regimes has the same interim forward.

    The first signal is a noisy terminal tertile. The second splits the posterior
    into two equal masses at the same mean. The extremal split maximizes the
    conditional put at the specified strike. Both signals are observed at the
    interim date, and neither reveals a terminal realization.
    """
    if not 0 <= informativeness <= 1 or not 0 <= regime_strength <= 1:
        raise ValueError("Signal strengths must be between zero and one.")
    x, p = law.atoms, law.probabilities
    edges = np.searchsorted(np.cumsum(p), [1 / 3, 2 / 3])
    bucket = np.digitize(np.arange(len(x)), edges, right=True)
    conditional = (1 - informativeness) / 3 + informativeness * (np.arange(3)[:, None] == bucket)
    normalized_put = np.maximum(evaluation_strike / law.forward - x, 0.0)
    paths, states = [], []
    for i, allocation in enumerate(conditional):
        joint = p * allocation
        mass = joint.sum()
        if mass <= 0:
            continue
        mu = (joint @ x) / mass
        # Express the split on posterior probabilities to condition the solver.
        posterior = joint / mass
        split = linprog(
            -normalized_put,
            A_eq=[np.ones(len(x)), x - mu],
            b_eq=[0.5, 0.0],
            bounds=list(zip(np.zeros(len(x)), posterior)),
            method="highs",
            options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
        )
        if not split.success:
            raise ArithmeticError(split.message)
        raw = np.clip(split.x, 0.0, posterior)
        high = mass * (regime_strength * raw + (1 - regime_strength) * 0.5 * posterior)
        low = joint - high
        for regime, row in [("low_put", low), ("high_put", high)]:
            weight = float(row.sum())
            if weight <= 0 or abs(weight - mass / 2) > 5e-9 or abs(row @ (x - mu)) > 5e-10:
                raise ArithmeticError("Conditional martingale or equal-mass split failed.")
            paths.append(row)
            states.append(
                dict(
                    bucket=i,
                    regime=regime,
                    mass=weight,
                    forward=float(law.forward * mu),
                    conditional_put_t0_units=float(
                        law.discount * law.forward * (row @ normalized_put) / weight
                    ),
                )
            )
    weights = np.asarray(paths)
    if np.min(weights) < -1e-14 or np.max(abs(weights.sum(axis=0) - p)) > 2e-13:
        raise ArithmeticError("Lift changed the calibrated terminal marginal.")
    return states, weights


def compare_lifts(law, strike):
    experiments = []
    for information, regime in [(0.5, 0.0), (0.5, 0.8), (0.85, 0.8)]:
        states, joint = lift(law, strike, information, regime)
        fwd = np.array([s["forward"] for s in states])
        terminal = law.forward * law.atoms
        forward_start = law.discount * np.sum(
            joint * np.maximum(terminal[None, :] - fwd[:, None], 0.0)
        )
        aft = law.discount * np.sum(joint * np.maximum(strike - terminal, 0.0))
        experiments.append(
            dict(
                informativeness=information,
                regime_strength=regime,
                states=states,
                terminal_put=float(aft),
                forward_start=float(forward_start),
                terminal_mass_error=float(np.max(abs(joint.sum(axis=0) - law.probabilities))),
            )
        )
    return dict(
        strike=strike,
        dates="0, T/2, T",
        units="time-zero discounted index points",
        terminal_model_put=float(law.prices([strike])[0, 1]),
        alternatives=experiments,
    )
