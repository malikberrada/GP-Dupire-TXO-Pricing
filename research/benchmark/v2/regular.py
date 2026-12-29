"""Sparse SVI with joint historical regularisation. Raw controls are retained."""

from env2 import np, pd, key, tag, pool_map
import svi

GRID = [(w, h) for h in (0.025, 0.008) for w in (0.12, 0.32, 0.8, 2.0, 4.0)]


def fit_job(job):
    o, t, prior, configs = job
    return [svi.fit_svi(o, t, prior, hist=True, penalty=c) for c in configs]


def calibrations(folds, obs, prior, profiles, workers, cache, quiet=False):
    jobs = {
        tag(key(f)): (obs[tag(key(f))], f.train.t, prior, profiles)
        for f in folds
        if f.case == "sparse"
    }
    return pool_map(
        fit_job, jobs, workers, "SVI sparse x" + str(len(profiles)), cache, quiet
    )


def tune(folds, obs, prior, workers, cache, quiet=False):
    if not folds or any(not 20230101 <= f.day < 20250101 for f in folds):
        raise ValueError("Validation 2023-2024 uniquement")
    tab = calibrations(folds, obs, prior, GRID, workers, cache, quiet)
    stats = []
    for i, (weight, floor) in enumerate(GRID):
        sse = 0.0
        n = failed = 0
        for f in folds:
            if f.case != "sparse":
                continue
            k = tag(key(f))
            b = f.test
            r = tab[k][i]
            err = b.intrinsic + b.d * b.f * svi.prices(obs[k], b.x, r["params"]) - b.mid
            sse += err @ err
            n += len(err)
            failed += int(not r["success"])
        stats.append(
            dict(
                weight=weight,
                floor=floor,
                n=n,
                failures=failed,
                rmse=float(np.sqrt(sse / n)),
            )
        )
    best = min((r for r in stats if r["failures"] == 0), key=lambda r: r["rmse"])
    return pd.DataFrame(stats), (best["weight"], best["floor"])
