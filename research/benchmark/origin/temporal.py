"""Pricing components extracted from the original temporal.py for Better Dupire Regime."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp, roots_hermitenorm
from .bass import BassLift

class AtomicDynamics:
    def __init__(self, law, strikes):
        self.bass = BassLift(law)
        self.x = law.forward * law.atoms
        self.payoffs = np.stack(
            [
                np.maximum(self.x[:, None] - strikes, 0.0),
                np.maximum(strikes - self.x[:, None], 0.0),
            ],
            axis=-1,
        ).reshape(len(self.x), -1)
        self.cuts = self.bass.edges[1:-1]

    def forward(self, w, t):
        return float(self.bass.posterior(w, t) @ self.x)

    def jacobian(self, w, t):
        sd = np.sqrt(1 - t)
        return float(
            np.diff(self.x) @ np.exp(-0.5 * ((self.cuts - w) / sd) ** 2) / (np.sqrt(2 * np.pi) * sd)
        )

    def marks(self, w, t):
        p = self.bass.posterior(w, t)
        return float(p @ self.x), p @ self.payoffs


class Filter:
    """Observe daily forwards. Weight the regime likelihoods by the change of variable."""

    def __init__(self, dynamics):
        self.components = dynamics
        self.weights = np.full(len(dynamics), 1 / len(dynamics))
        self.states = np.zeros(len(dynamics))
        self.time = 0.0

    def observe(self, forward, t):
        dt = t - self.time
        if not 0 < dt or not t < 1:
            raise ValueError("Observation times must increase strictly before expiry.")
        new = np.array(
            [brentq(lambda w: d.forward(w, t) - forward, -40.0, 40.0) for d in self.components]
        )
        loglik = np.array(
            [
                -0.5 * (w - v) ** 2 / dt - np.log(d.jacobian(w, t))
                for d, w, v in zip(self.components, new, self.states)
            ]
        )
        post = np.log(np.maximum(self.weights, 1e-300)) + loglik
        self.weights = np.exp(post - logsumexp(post))
        self.states, self.time = new, t

    def marks(self):
        return self.weights @ np.array(
            [d.marks(w, self.time)[1] for d, w in zip(self.components, self.states)]
        )

    def minimum_variance_hedge(self, until, order):
        z, quadrature = roots_hermitenorm(order)
        quadrature = quadrature / np.sqrt(2 * np.pi)
        f0 = self.weights @ np.array(
            [d.forward(w, self.time) for d, w in zip(self.components, self.states)]
        )
        h0 = self.marks()
        var, cov = 0.0, np.zeros_like(h0)
        for d, w, gamma in zip(self.components, self.states, self.weights):
            if gamma == 0:
                continue
            values = [d.marks(w + np.sqrt(until - self.time) * v, until) for v in z]
            change = np.array([v[0] for v in values]) - f0
            marks = np.stack([v[1] for v in values])
            var += gamma * (quadrature @ change**2)
            cov += gamma * ((quadrature * change) @ (marks - h0))
        if var <= 0:
            raise ArithmeticError("No forward variation over the hedge period.")
        return cov / var, var


