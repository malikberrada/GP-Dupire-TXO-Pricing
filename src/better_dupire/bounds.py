"""Fixed-carry European bounds, with an unbounded underlying, via a linear program."""

import numpy as np
from scipy.optimize import linprog


def price_bounds(book, k, cp=-1):
    if not np.isfinite(k) or k <= 0 or cp not in (-1, 1):
        raise ValueError("Invalid target")
    # Beyond the last strike, affine payoffs require an extra first moment only.
    x = np.unique(np.r_[0.0, book.x, k / book.f])
    pay = np.maximum(book.cp[:, None] * (x - book.x[:, None]), 0)
    pay = np.column_stack([pay, (book.cp == 1).astype(float)])
    target = np.r_[np.maximum(cp * (x - k / book.f), 0), float(cp == 1)]
    df = book.d * book.f
    args = dict(
        A_ub=np.vstack([pay, -pay]),
        b_ub=np.r_[book.ask, -book.bid] / df,
        A_eq=np.array([np.r_[np.ones_like(x), 0], np.r_[x, 1]]),
        b_eq=[1.0, 1.0],
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-10,
            "dual_feasibility_tolerance": 1e-10,
        },
    )

    def extreme(sign):
        res = linprog(sign * target, **args)
        if not res.success:
            raise ValueError(f"Inconsistent carry/quotes or LP failure: {res.message}")
        mass, extra = res.x[-2:]
        witness = bool(extra <= 1e-11 or mass > 1e-11)
        return float(sign * res.fun * df), witness

    low, lo = extreme(1)
    high, hi = extreme(-1)
    return dict(lower=low, upper=high, lower_witness=lo, upper_witness=hi)
