"""Fixed validation design. Test quotes are never passed into tuning."""

from dataclasses import asdict
from itertools import product
import numpy as np
from .prior import Config, observations
from .model import fit


def candidates():
    yield Config()
    for noise, length, amp, (h, r) in product(
        [0.28, 0.70],
        [0.38, 0.85, 1.4],
        [0.009, 0.034],
        [(0.135, 0.000009), (0.225, 0.00025)],
    ):
        yield Config(noise, length, amp, h, r)


def evaluate_candidate(cfg, folds, e, prior):
    prev = None
    day = None
    sse = sae = outside = hits = n = 0
    for f, obs in folds:
        if day != f.day:
            prev = None
        day = f.day
        sl = fit(f.train, cfg, e, prior, prev, obs)
        b = f.test
        p = sl.price(b.k, b.cp)
        err = np.abs(p - b.mid)
        sse += err @ err
        sae += err.sum()
        outside += np.maximum(err - b.half, 0).sum()
        hits += np.sum(err <= b.half + 1e-5)
        n += len(err)
        prev = sl
    return dict(
        **asdict(cfg),
        n=n,
        rmse=float(np.sqrt(sse / n)),
        mae=float(sae / n),
        outside=float(outside / n),
        inside=int(hits),
    )


def prepare(folds, e):
    if not folds or any(f.day < 20230101 or f.day >= 20250101 for f in folds):
        raise ValueError("Validation dates must be in 2023–2024")
    return [(f, observations(f.train, e)) for f in folds]


def select(rows):
    best = min(rows, key=lambda r: r["rmse"])
    return Config(**{k: best[k] for k in asdict(Config())})
