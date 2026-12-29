"""Deterministic extension of the observation protocol. Price labels never enter jobs."""

from itertools import combinations
import numpy as np
from base4 import (
    candidate,
    original_pairs,
    eligible,
    distance,
    require,
    STRENGTHS,
    fit_terminal,
    training_curve,
    Infeasible,
    TerminalLaw,
)
from origin.temporal import AtomicDynamics, Filter
from origin.lift import lift
from origin import terminal
import regimes


def market_cost(store, k, F):
    cb, ca, pb, pa = store[k]
    # All quantities observable before evaluating any option in the scoring fold.
    return ((ca - cb) + (pa - pb) + abs((ca + cb - pa - pb) / 2 - (F - k))) / F


def grids(store, F, max_n, preferred=()):
    """Enumerate small real subsets. Retain visible pairs, span the forward and minimize quote costs."""
    if len(store) < 3:
        return
    chosen = set(preferred).intersection(store)
    costs = {k: market_cost(store, k, F) for k in store}
    ordered = sorted(
        store, key=lambda k: (k not in chosen, costs[k] + 0.20 * abs(k / F - 1), k)
    )
    pool = set(ordered[:9])
    for direction in [1, -1]:
        group = [k for k in store if direction * (k - F) >= 0]
        pool.update(
            sorted(group, key=lambda k: (costs[k] + 0.20 * abs(k / F - 1), k))[:2]
        )
    pool = sorted(pool)

    def rank(ks):
        # Primary: more original strikes. Secondary: span and liquidity at given cardinality.
        return (
            -len(set(ks) & chosen),
            not (ks[0] <= F <= ks[-1]),
            sum(costs[k] + 0.20 * abs(k / F - 1) for k in ks) / len(ks)
            + 0.0003 * F / (ks[-1] - ks[0]),
            ks,
        )

    for m in range(min(5, max_n, len(pool)), 2, -1):
        for ks in sorted(combinations(pool, m), key=rank)[:16]:
            yield ks


def path_to(target, day, track):
    return [
        (t, v)
        for t, v in sorted(track[target.expiry].items())
        if day < t <= target.date
    ]


def matching(z, chain, track, plans):
    today = eligible(z, chain, z.date)
    history = []
    for day, F in sorted(track[z.expiry].items(), reverse=True):
        if day >= z.date:
            continue
        if distance(z.date, day) > 31:
            break
        L = distance(z.expiry, day)
        hist = eligible(z, chain, day, plans.get((z.case, day, L)))
        if len(hist) >= 3:
            history.append((day, F, hist, path_to(z, day, track)))
    return today, history


def lift_marks(q, r, k, cp, path, start, expiry):
    """Apply the original terminal and temporal engines with the replay clock."""
    require(
        len(path) > 0 and start < path[0][0] and path[-1][0] < expiry,
        "Dates de filtrage",
    )
    d, F = r["d"], r["f"]
    fn = terminal.entropy_projection
    try:
        if r.get("retry"):
            terminal.entropy_projection = regimes.hat_entropy
        law = fit_terminal(q, d, F, r["strength"])
    finally:
        terminal.entropy_projection = fn
    atm = min((float(p.k) for p in q), key=lambda x: abs(x - F))
    _, split = lift(law, atm, informativeness=0.0, regime_strength=0.8)
    components = []
    for rows in (split[::2], split[1::2]):
        w = rows.sum(axis=0)
        components.append(
            AtomicDynamics(TerminalLaw(law.atoms, w / w.sum(), d, F, {}), k)
        )
    filt = Filter(components)
    ticks = 96 * distance(expiry, start) - 1
    for t, forward in path:
        u = 96 * distance(t, start) / ticks
        filt.observe(forward, u)
    disc = d ** (1 - u)
    marks = disc * filt.marks().reshape(-1, 2)
    err = np.max(np.abs(marks[:, 0] - marks[:, 1] - disc * (forward - k)))
    require(
        np.isfinite(marks).all() and np.isfinite(filt.weights).all() and err < 1e-5,
        "Filtre temporel invalide",
    )
    return np.where(cp > 0, marks[:, 0], marks[:, 1]), dict(
        elapsed=u,
        forecast_d=disc,
        forecast_f=forward,
        posterior=filt.weights.tolist(),
        parity_error=err,
    )


def log_segment(z, store, ks, day, ix, fit, route, path):
    k, cp = z.target()
    require(not set(ks).intersection(k[ix]), "Strike évalué utilisé dans son prix")
    require(
        len(ks) >= 3 and len(ks) <= len(z.visible) and len(ks) == len(set(ks)),
        "Budget de paires",
    )
    require(
        all(
            r["folds"] == len(ks) for r in fit["cv"] if r["strength"] == fit["strength"]
        ),
        "Validation incomplète",
    )
    out = dict(fit)
    if day < z.date:
        pts, fields = lift_marks(
            original_pairs(store, ks), fit, k[ix], cp[ix], path, day, z.expiry
        )
        out["pts"] = pts.tolist()
        out.update(fields)
    require(
        len(out["pts"]) == len(ix) and np.isfinite(out["pts"]).all(), "Prix incomplets"
    )
    out.update(
        route=route,
        start=day,
        idx=ix.tolist(),
        strikes=list(ks),
        legs=[store[k] for k in ks],
        path=path,
    )
    return out


def diagnose(z, today):
    """Collect genuine leave-one-pair-out infeasibility information independently of outer scores."""
    q = original_pairs(today, z.visible)
    results = []
    for i, held in enumerate(q):
        sub = q[:i] + q[i + 1 :]
        try:
            _, d, F = training_curve(sub)
        except Infeasible as e:
            results.append(dict(strike=float(held.k), strength=None, reason=str(e)))
            continue
        for s in STRENGTHS:
            try:
                fit_terminal(sub, d, F, s)
            except (Infeasible, ArithmeticError, ValueError) as e:
                results.append(dict(strike=float(held.k), strength=s, reason=str(e)))
    return results


def extend(z, today, history, initial):
    """Decisions use quote geometry and success of the original solver, never pricing errors."""
    k, cp = z.target()
    idx = np.arange(len(k))
    pref = tuple(sorted(set(z.visible) & today.keys()))
    trace = []
    cv_fail = (
        diagnose(z, today)
        if len(pref) == len(z.visible) and initial["status"] != "ok"
        else []
    )

    def result(*parts):
        return dict(
            direct=initial["status"],
            observed=len(pref),
            available=len(today),
            steps=trace,
            cv_failed=cv_fail,
            parts=list(parts),
        )

    if initial["status"] == "ok":
        kind = "strict" if len(pref) == len(z.visible) else "visible"
        return result(log_segment(z, today, pref, z.date, idx, initial, kind, []))
    seen = set()

    def seek(store, day, trial, route, ix, path):
        for ks in trial:
            key = (int(day), tuple(ks), tuple(ix))
            if key in seen:
                continue
            seen.add(key)
            if day == z.date and ks == pref:
                continue
            fit = candidate(store, ks, (k[ix], cp[ix]))
            if fit["status"] == "ok":
                try:
                    return log_segment(z, store, ks, day, ix, fit, route, path)
                except (ValueError, ArithmeticError, RuntimeError) as err:
                    if day == z.date:
                        raise
                    fit = {"status": "filter_failed", "reason": str(err)}
            trace.append(
                dict(day=day, ks=ks, status=fit["status"], reason=fit.get("reason", ""))
            )
        return None

    subset = {j: today[j] for j in pref}
    segment = seek(
        subset, z.date, grids(subset, z.f, len(z.visible), pref), "subset", idx, []
    )
    if segment is not None:
        return result(segment)
    segment = seek(
        today, z.date, grids(today, z.f, len(z.visible), pref), "expanded", idx, []
    )
    if segment is not None:
        return result(segment)
    # Prefer one common opening book excluding every contemporary target strike.
    for day, F, store, path in history:
        allowed = {j: v for j, v in store.items() if j not in z.k}
        segment = seek(
            allowed, day, grids(allowed, F, len(z.visible)), "temporal", idx, path
        )
        if segment is not None:
            return result(segment)
    # If a single book is impossible, reserve BOTH legs of each evaluated strike
    # even historically, and split the forecasts deterministically without labels.
    parts = []
    unresolved = idx
    for day, F, store, path in history:
        while len(unresolved):
            # Maximize the number covered by a single subfold, then prefer more pairs.
            remaining = set(k[unresolved])
            candidates = list(grids(store, F, len(z.visible)))
            candidates.sort(key=lambda ks: (len(remaining.intersection(ks)), -len(ks)))
            before = len(unresolved)
            for ks in candidates:
                use = unresolved[~np.isin(k[unresolved], ks)]
                if len(use) == 0:
                    continue
                segment = seek(store, day, [ks], "temporal_split", use, path)
                if segment is None:
                    continue
                parts.append(segment)
                unresolved = np.setdiff1d(unresolved, use)
                if not len(unresolved):
                    return result(*parts)
                break
            if before == len(unresolved):
                break
    raise RuntimeError("Aucune calibration réelle suffisante pour " + z.tag)
