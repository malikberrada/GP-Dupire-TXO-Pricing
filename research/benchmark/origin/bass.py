"""Continuous one-factor Bass martingale with the fitted finite terminal law."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri, roots_hermitenorm


class BassLift:
    def __init__(self, law):
        self.law = law
        p = law.probabilities / law.probabilities.sum()
        cdf = np.clip(np.cumsum(p)[:-1], 0.0, 1.0)
        survival = np.clip(np.cumsum(p[::-1])[::-1][1:], 0.0, 1.0)
        cuts = np.where(cdf <= 0.5, ndtri(cdf), -ndtri(survival))
        self.edges = np.r_[-np.inf, cuts, np.inf]

    def posterior(self, w, t):
        """B(t)=w on Brownian time [0,1]. Conditional law of the terminal atoms."""
        if not 0 <= t < 1:
            raise ValueError("Require 0 <= t < 1.")
        z = (self.edges - w) / np.sqrt(1 - t)
        p = np.where(z[:-1] > 0, ndtr(-z[:-1]) - ndtr(-z[1:]), ndtr(z[1:]) - ndtr(z[:-1]))
        if np.min(p) < -1e-13 or abs(p.sum() - 1.0) > 1e-12:
            raise ArithmeticError("Invalid conditional probabilities.")
        return p

    def score_prices(self, strikes):
        p = self.posterior(0.0, 0.0)
        x = self.law.atoms * self.law.forward
        k = np.asarray(strikes)[:, None]
        return self.law.discount * np.column_stack(
            [np.maximum(x - k, 0.0) @ p, np.maximum(k - x, 0.0) @ p]
        )

    def midterm(self, forward, strike, t=0.5):
        x = self.law.atoms * self.law.forward
        w = brentq(lambda w: self.posterior(w, t) @ x - forward, -30.0, 30.0)
        p = self.posterior(w, t)

        def forward_start(order):
            z, weights = roots_hermitenorm(order)
            probs = np.asarray([self.posterior(v * np.sqrt(t), t) for v in z])
            levels = probs @ x
            expected = np.sum(probs * np.maximum(x - levels[:, None], 0.0), axis=1)
            return self.law.discount * float(weights @ expected) / np.sqrt(2 * np.pi)

        price = forward_start(192)
        return dict(
            forward=forward,
            strike=strike,
            brownian_state=w,
            conditional_put_t0_units=self.law.discount * float(p @ np.maximum(strike - x, 0.0)),
            forward_start=price,
            quadrature_change=abs(price - forward_start(96)),
        )
