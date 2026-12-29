"""Local refinement of GP calibration on the original validation window, before scoring."""

from common import np, pd, CASES, tag, key, read, dump, tqdm
from better_dupire.prior import Config
from better_dupire.optimize import evaluate_candidate, select
from itertools import product
from dataclasses import replace


def flat_prior():
    return {
        "groups": [dict(mu=[0.0] * 4, cov=np.zeros((4, 4)).tolist()) for _ in range(4)]
    }


def grid(cfg):
    yield cfg
    for n, l, a in product((0.45, 1.0, 1.65), (0.72, 1.28), (0.5, 1.0, 1.6)):
        yield replace(
            cfg, noise=n * cfg.noise, length=l * cfg.length, amplitude=a * cfg.amplitude
        )


def tune(val, obs, prior, base, e, cache=None, quiet=False):
    if not all(20230101 <= f.day < 20250101 for f in val):
        raise ValueError("Expected validation only")
    records = []
    selected = {}
    for case in CASES:
        parts = [(f, obs[tag(key(f))]) for f in val if f.case == case]
        configs = list(grid(Config(**base[case])))
        rows = []
        with tqdm(
            total=len(configs),
            desc="GP validation " + case,
            unit="cfg",
            disable=quiet,
            dynamic_ncols=True,
        ) as bar:
            for i, cfg in enumerate(configs):
                file = cache / (case + str(i) + ".json") if cache else None
                if file and file.exists():
                    r = read(file)
                else:
                    r = evaluate_candidate(cfg, parts, e, prior)
                    if file:
                        dump(file, r)
                rows.append(r)
                bar.set_postfix(best=f"{min(t['rmse'] for t in rows):.5f}")
                bar.update()
        selected[case] = select(rows)
        records.extend(dict(case=case, **r) for r in rows)
    return pd.DataFrame(records), selected
