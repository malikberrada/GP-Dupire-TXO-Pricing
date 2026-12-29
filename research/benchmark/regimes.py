"""Strict application of the author's archived method to observed visible pairs."""

from common import np, key, tag
from fractions import Fraction
from origin.selection import Book, Pair, training_curve, choose_strength
from origin.terminal import fit_terminal, Infeasible


def real_quotes(df):
    q = df[df.date >= 20250101]
    out = {}
    for day, n, k, cp, bid, ask in q[
        ["date", "days", "K", "cp", "bid", "ask"]
    ].itertuples(index=False, name=None):
        ix = (int(day), int(n), float(k), int(cp))
        if ix in out:
            raise ValueError("Duplicate listed leg")
        out[ix] = (float(bid), float(ask))
    return out


def pairs(f, lookup):
    b = f.train
    case, date, n = key(f)
    paper = case not in ("distributed", "sparse")
    legs = {(k, int(c)): (bid, ask) for k, c, bid, ask in zip(b.k, b.cp, b.bid, b.ask)}
    result = []
    for x in np.unique(b.k):
        k = Fraction(str(x))
        r = []
        for side in (1, -1):
            item = legs.get((x, side)) if paper else lookup.get((date, n, x, side))
            if item is None or not 0 <= item[0] <= item[1]:
                return []
            if (x, side) in legs and item != legs[x, side]:
                raise ValueError("Different visible quotes")
            r.append(Book(str(side), k, *[Fraction(str(v)) for v in item]))
        result.append(Pair(k, *r))
    return result


def strict(job):
    quotes, d0, f0, k, cp = job
    if not quotes:
        return {"status": "missing_pair"}
    step = "parity"
    try:
        if d0 is None:
            _, d, fw = training_curve(quotes)
        else:
            d, fw = d0, f0
        step = "selection"
        strength, losses = choose_strength(quotes)
        step = "terminal"
        law = fit_terminal(quotes, d, fw, strength)
        prices = law.prices(k)
        return dict(
            status="ok",
            strength=strength,
            d=d,
            f=fw,
            cv=losses,
            pts=np.where(cp > 0, prices[:, 0], prices[:, 1]).tolist(),
            **{a: b for a, b in law.diagnostics.items() if a != "strength"},
        )
    except (Infeasible, ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        return {
            "status": step
            + ("_infeasible" if isinstance(exc, Infeasible) else "_numerical"),
            "reason": str(exc)[:300],
        }


def strict_jobs(df, test):
    lookup = real_quotes(df)
    return {
        tag(key(f)): (
            pairs(f, lookup),
            *((f.train.d, f.train.f) if f.case == "p2_shared_carry" else (None, None)),
            f.test.k,
            f.test.cp,
        )
        for f in test
    }


def parity_pairs(b):
    """One observed OTM interval at each strike. Its other leg adds no information."""
    d = Fraction(str(b.d))
    fw = Fraction(str(b.f))
    out = []
    for k, cp, bid, ask in zip(b.k, b.cp, b.bid, b.ask):
        k = Fraction(str(k))
        spread = d * (fw - k)
        if cp * (fw - k) > 0:
            raise ValueError("Expecting OTM observations")
        legs = []
        for sign in [1, -1]:
            extra = max(0, sign * spread)
            legs.append(
                Book(
                    str(sign), k, Fraction(str(bid)) + extra, Fraction(str(ask)) + extra
                )
            )
        out.append(Pair(k, *legs))
    return out


def parity_jobs(test):
    return {
        tag(key(f)): (parity_pairs(f.train), f.train.d, f.train.f, f.test.k, f.test.cp)
        for f in test
        if f.case in ("distributed", "sparse")
    }


def hat_entropy(prior, A, target):
    """Same KL minimization in a piecewise linear basis, including normalization."""
    # The original feature set is {1, x-1, OTM_i}. All its breakpoints are grid atoms.
    x = A[0] + 1.0
    idx = (
        [0]
        + [
            (np.count_nonzero(r) if r[0] > 0 else len(x) - 1 - np.count_nonzero(r))
            for r in A[1:]
        ]
        + [len(x) - 1]
    )
    knots = x[idx]
    if np.any(np.diff(knots) <= 0):
        raise ArithmeticError("Invalid hat knots")
    j = np.searchsorted(knots[1:-1], x, side="right")
    w = (x - knots[j]) / (knots[j + 1] - knots[j])
    H = np.zeros((len(knots), len(x)))
    H[j, np.arange(len(x))] = 1 - w
    H[j + 1, np.arange(len(x))] = w
    basis = np.vstack((np.ones(len(idx)), A[:, idx]))
    rhs = np.linalg.solve(basis, np.r_[1.0, target])
    if min(rhs) < -1e-9 or np.max(abs(basis[1:] @ H - A)) > 1e-11:
        raise ArithmeticError("Out of moment cone")
    rhs = np.maximum(rhs, 0.0)
    logp = np.log(prior)
    v = np.zeros(len(rhs))
    for it in range(800):
        if it == 150:
            from scipy.special import logsumexp
            from scipy.optimize import minimize

            def dual(u):
                lp = logp + u @ H
                lz = logsumexp(lp)
                return lz - rhs @ u, H @ np.exp(lp - lz) - rhs

            u = minimize(
                dual,
                v,
                method="L-BFGS-B",
                jac=True,
                options={
                    "gtol": 1.0e-12,
                    "ftol": 1.0e-15,
                    "maxiter": 4000,
                    "maxls": 60,
                },
            ).x
            v = u - logsumexp(logp + u @ H)
        lp = logp + v @ H
        p = np.exp(lp)
        test = p / p.sum()
        if abs(p.sum() - 1) < 1.0e-11 and np.max(abs(A @ test - target)) < 3.0e-11:
            return test
        grad = H @ p - rhs
        G = (H * p) @ H.T
        scale = np.sqrt(np.maximum(G.diagonal(), 1.0e-90))
        step = (
            np.linalg.lstsq(G / scale[:, None] / scale, grad / scale, rcond=1.0e-14)[0]
            / scale
        )
        direction = step @ H
        # Newton decrease for sum(exp(logp+vH)) - v.rhs. expm1 avoids cancellation.
        t = min(1.0, 20.0 / max(20.0, -direction.min()))
        for _ in range(75):
            diff = p @ np.expm1(-t * direction) + t * (step @ rhs)
            if diff <= -1.0e-4 * t * (grad @ step) + 1.0e-18:
                break
            t *= 0.5
        v -= t * step
    raise ArithmeticError("KL dual (hat basis) did not converge")


def retry(job):
    # Executed in an isolated worker process. Preserve exactly the original LP and acceptance criteria.
    from origin import terminal

    fn = terminal.entropy_projection
    try:
        terminal.entropy_projection = hat_entropy
        return strict(job)
    finally:
        terminal.entropy_projection = fn
