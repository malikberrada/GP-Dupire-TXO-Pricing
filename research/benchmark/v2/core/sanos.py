"""Black mixture cross-check and session grouping from the first extension."""

import numpy as np
from scipy.special import ndtr


def kernel(x, a, s):
    """Normalized OTM leg for each component. At a common mean this equals call minus intrinsic."""
    x = np.asarray(x)[:, None]
    side = np.where(x < 1, -1.0, 1.0)
    if s == 0:
        return np.maximum(side * (a - x), 0.0)
    d = np.log(a / x) / s + s / 2
    return np.maximum(0.0, side * (a * ndtr(side * d) - x * ndtr(side * (d - s))))


def dates(folds):
    d = {}
    for f in folds:
        d.setdefault(f.case + "_" + str(f.day), []).append(f)
    return d
