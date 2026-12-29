"""Extracts from original Windows replication. See LICENSE and METHODE.md."""
import numpy as np
from .terminal import fit_terminal, Infeasible
STRENGTHS = (0., 0.5, 1., 1.5, 2.)
from dataclasses import dataclass
from fractions import Fraction as F



@dataclass(frozen=True)
class Book:
    id: str
    strike: F
    bid: F
    ask: F


@dataclass(frozen=True)
class Pair:
    k: F                         # listed strike, in index points
    call: Book
    put: Book

    @property
    def strip(self):
        return self.call.bid-self.put.ask, self.call.ask-self.put.bid


def clip(poly, inequality):
    """Exact half-plane intersection, including points and line segments."""
    out = []
    for i, point in enumerate(poly):
        other = poly[i-1]
        u, v = inequality(other), inequality(point)
        if (u < 0 < v) or (v < 0 < u):
            f = u/(u-v)
            out.append(tuple(a+f*(b-a) for a,b in zip(other,point)))
        if v >= 0:
            out.append(point)
    return list(dict.fromkeys(out))


def parity(pairs, discount=None):
    """Vertices (D,A=DF) enclosing all feasible curves, no assumed rate band."""
    p, q = pairs[0], pairs[-1]
    width = q.k-p.k
    dl = max(max(v.put.bid/v.k for v in pairs),(p.strip[0]-q.strip[1])/width)
    dh = (p.strip[1]-q.strip[0])/width
    if discount:
        dl, dh = max(dl, F(discount[0])), min(dh,F(discount[1]))
    al, ah = max(v.call.bid for v in pairs), p.strip[1]+p.k*dh
    if dl > dh or al > ah:
        return []
    poly = list(dict.fromkeys([(dl,al),(dh,al),(dh,ah),(dl,ah)]))
    for pair in pairs:
        lo, hi = pair.strip
        poly = clip(poly,lambda x:x[1]-pair.k*x[0]-lo)
        poly = clip(poly,lambda x:hi-x[1]+pair.k*x[0])
        if not poly:
            break
    return poly


def curves(panel):
    """Select the midpoint of the 95-pair discount range, then midpoint of its DF slice."""
    poly = [tuple(map(F, v)) for v in panel["expected_parity"]["vertices_D_DF"]]
    discount = (max(p[0] for p in poly) + min(p[0] for p in poly)) / 2
    section = clip(clip(poly, lambda p: p[0] - discount), lambda p: discount - p[0])
    if not section or any(x[0] != discount for x in section):
        raise ArithmeticError("Empty conditional parity section")
    prepaid = (min(x[1] for x in section) + max(x[1] for x in section)) / 2
    return discount, prepaid / discount


def training_curve(pairs):
    poly = parity(pairs)
    if not poly:
        raise Infeasible("Empty put-call parity region.")
    panel = {"expected_parity": {"vertices_D_DF": poly}}
    discount, forward = curves(panel)
    return panel, float(discount), float(forward)


def books(pairs):
    bid, ask = [], []
    for p in pairs:
        bid.append([float(p.call.bid), float(p.put.bid)])
        ask.append([float(p.call.ask), float(p.put.ask)])
    return np.asarray(bid), np.asarray(ask)


def choose_strength(train):
    # The test observations are absent from this function, including their carries.
    losses = []
    for strength in STRENGTHS:
        score, used = 0.0, 0
        for i, held in enumerate(train):
            subset = train[:i] + train[i + 1 :]
            try:
                _, d, f = training_curve(subset)
                model = fit_terminal(subset, d, f, strength)
            except Infeasible:
                continue
            price = model.prices([float(held.k)])
            bid, ask = books([held])
            # Both legs contribute equally. Floor one half-spread at half an index point.
            score += np.mean(np.abs(price - (bid + ask) / 2) / np.maximum((ask - bid) / 2, 0.5))
            used += 1
        losses.append(dict(strength=strength, mean_loss=score / used if used else None, folds=used))
    comparable = [r for r in losses if r["folds"] == len(train)]
    if not comparable:
        raise Infeasible("No prior has a complete set of feasible training-only validation folds.")
    best = min(comparable, key=lambda r: (r["mean_loss"], r["strength"]))
    return best["strength"], losses


