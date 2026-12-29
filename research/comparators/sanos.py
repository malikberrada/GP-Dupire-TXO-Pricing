"""Independent implementation of SANOS v4, §4.2 MDL, omega=0. All tenors calibrated jointly."""

import numpy as np
from scipy.special import ndtr
from scipy.optimize import linprog
from scipy.sparse import block_diag, csr_matrix, vstack, hstack, eye

# (variance fraction, penalty): grid selected on 2023–24 only
GRID = (
    (0.10, "mid"),
    (0.25, "mid"),
    (0.50, "mid"),
    (0.75, "mid"),
    (0.25, "box"),
    (0.50, "box"),
    (0.85, "mid"),
    (0.95, "mid"),
    (0.75, "box"),
    (0.90, "box"),
)


def kernel(x, a, s):
    """Normalized OTM leg for each component. At a common mean this equals call minus intrinsic."""
    x = np.asarray(x)[:, None]
    side = np.where(x < 1, -1.0, 1.0)
    if s == 0:
        return np.maximum(side * (a - x), 0.0)
    d = np.log(a / x) / s + s / 2
    return np.maximum(0.0, side * (a * ndtr(side * d) - x * ndtr(side * (d - s))))


def knots(obs):
    vol = max(o[-1] for o in obs)
    lo = min(-6 * vol, min(np.log(o[0].min()) for o in obs) - vol)
    hi = max(6 * vol, max(np.log(o[0].max()) for o in obs) + vol)
    seq = []
    for x, _, _, _, atm in obs:
        # No held-out strikes. Refine large gaps in log-strike and add exterior nodes.
        u = np.unique(np.r_[lo, np.log(x), 0.0, hi])
        steps = np.minimum(
            32, np.maximum(1, np.ceil(np.diff(u) / (0.65 * atm)).astype(int))
        )
        a = np.unique(
            np.r_[
                np.exp(
                    np.concatenate(
                        [
                            np.linspace(l, r, n, endpoint=False)
                            for l, r, n in zip(u[:-1], u[1:], steps)
                        ]
                    )
                ),
                np.exp(hi),
            ]
        )
        seq.append(a)
    return seq


def surface(obs, eta=0.25, penalty="box"):
    if not 0 < eta < 1 or penalty not in ("mid", "box"):
        raise ValueError("SANOS profile")
    support = knots(obs)
    n = np.array([len(z) for z in support])
    N = int(n.sum())
    ind = np.r_[0, np.cumsum(n)]
    # Increasing smoothing variance under non-monotone ATM data.
    std = []
    for o in obs:
        std.append(max(np.sqrt(eta) * o[-1], std[-1] * (1 + 1.0e-6) if std else 0.0))
    eq = block_diag([np.array([np.ones(len(a)), a - 1]) for a in support], format="csr")
    y = np.concatenate([o[1] / o[2] for o in obs])
    B = block_diag(
        [kernel(o[0], a, s) / o[2][:, None] for o, a, s in zip(obs, support, std)],
        format="csr",
    )
    m = len(y)
    # z bounds absolute scaled midpoint residuals. t bounds their excess over one.
    side = eye(m, format="csr")
    box = penalty == "box"
    z0 = csr_matrix((m, m if box else 0))
    rows = [hstack([B, -side, z0]), hstack([-B, -side, z0])]
    rhs = [y, -y]
    if box:
        rows.append(hstack([csr_matrix((m, N)), side, -side]))
        rhs.append(np.ones(m))
    for i in range(1, len(obs)):
        a = support[i][1:-1]
        rows.append(
            hstack(
                [
                    csr_matrix((len(a), ind[i - 1])),
                    csr_matrix(kernel(a, support[i - 1], 0)),
                    csr_matrix(-kernel(a, support[i], 0)),
                    csr_matrix((len(a), N - ind[i + 1] + (1 + box) * m)),
                ]
            )
        )
        rhs.append(np.zeros(len(a)))
    c = np.r_[
        np.zeros(N), np.ones(m) * (1e-8 if box else 1.0), np.ones(m if box else 0)
    ]
    A = hstack([eq, csr_matrix((2 * len(obs), len(c) - N))], format="csr")
    G = vstack(rows, format="csr")
    b = np.concatenate(rhs)
    for method, tol, presolve in [
        ("highs-ds", 1.0e-9, True),
        ("highs-ipm", 1.0e-10, False),
        ("highs-ds", 1.0e-10, False),
        ("highs-ipm", 1.0e-10, True),
    ]:
        res = linprog(
            c,
            A_ub=G,
            b_ub=b,
            A_eq=A,
            b_eq=np.tile([1.0, 0.0], len(obs)),
            bounds=(0, None),
            method=method,
            options={
                "presolve": presolve,
                "primal_feasibility_tolerance": tol,
                "dual_feasibility_tolerance": 1.0e-10,
                "ipm_optimality_tolerance": 1e-11,
            },
        )
        if res.success and (
            np.max(abs(A @ res.x - np.tile([1.0, 0.0], len(obs)))) < 1.0e-9
            and res.x[:N].min() >= -1.0e-10
            and np.max(G @ res.x - b) < 1.0e-6
        ):
            break
    else:
        raise ArithmeticError(
            "SANOS infeasible after solver checks " + str(res.message)
        )
    if not res.success:
        raise ArithmeticError("SANOS " + res.message)
    for i, a in enumerate(support):
        p = res.x[ind[i] : ind[i + 1]]
        p[:] = np.maximum(p, 0)
        p /= p.sum()
        err = 1.0 - a @ p
        j = int(np.argmax(p))
        end = len(a) - 1 if err > 0 else 0
        delta = err / (a[end] - a[j])
        p[j] -= delta
        p[end] += delta
    result = []
    for i, (a, s) in enumerate(zip(support, std)):
        p = res.x[ind[i] : ind[i + 1]]
        mass = abs(p.sum() - 1)
        mean = abs(a @ p - 1)
        cal = 0.0
        if i:
            knots_all = np.union1d(a, support[i - 1])
            cal = max(
                0.0,
                (
                    kernel(knots_all, support[i - 1], 0) @ res.x[ind[i - 1] : ind[i]]
                    - kernel(knots_all, a, 0) @ p
                ).max(),
            )
        if max(mass, mean, cal, -p.min()) > 2.0e-8:
            raise ArithmeticError(
                f"SANOS violation {mass} {mean} {cal} {p.min()} {method} {tol}"
            )
        result.append(
            dict(
                support=a.tolist(),
                mass=p.tolist(),
                h=float(s),
                objective=float(res.fun),
                method=method,
                tol=tol,
                presolve=presolve,
                cal=cal,
                mass_err=mass,
                mean_err=mean,
                min_prob=p.min(),
            )
        )
    return result


def price(x, r):
    return kernel(x, np.array(r["support"]), r["h"]) @ np.array(r["mass"])


def validation_job(job):
    obs, xs = job
    return [
        [price(x, fit).tolist() for fit, x in zip(surface(obs, *params), xs)]
        for params in GRID
    ]


def dates(folds):
    d = {}
    for f in folds:
        d.setdefault(f.case + "_" + str(f.day), []).append(f)
    return d


def make_jobs(val, obs):
    from common import key, tag

    return {
        k: ([obs[tag(key(f))] for f in g], [f.test.x for f in g])
        for k, g in dates(val).items()
    }


def scores(val, vals):
    from common import CASES, pd

    if not all(20230101 <= f.day < 20250101 for f in val):
        raise ValueError("Invalid validation date")
    rows = []
    for case in CASES:
        groups = dates([f for f in val if f.case == case])
        for i, (eta, penalty) in enumerate(GRID):
            e = np.concatenate(
                [
                    f.test.f * f.test.d * np.array(z) + f.test.intrinsic - f.test.mid
                    for k, g in groups.items()
                    for f, z in zip(g, vals[k][i], strict=True)
                ]
            )
            rows.append(
                dict(
                    case=case,
                    index=i,
                    n=len(e),
                    eta=eta,
                    penalty=penalty,
                    rmse=np.mean(e * e) ** 0.5,
                    mae=abs(e).mean(),
                )
            )
    return pd.DataFrame(rows)
