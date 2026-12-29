"""Shared offline evaluation design. Training and scoring are separate."""

import os, hashlib, json

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"
from pathlib import Path
import sys as sys, time as time
import numpy as np, pandas as pd  # noqa: F401
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from better_dupire.market import monthly, split, paper, verify_data, load_quotes

CASES = ("distributed", "sparse")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    tmp.write_text(
        json.dumps(obj, allow_nan=False, indent=1, default=lambda x: x.item()),
        encoding="utf8",
    )
    tmp.replace(p)


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def key(f):
    return (f.case, int(f.day), int(round(f.train.t * 365)))


def tag(k):
    return "_".join(map(str, k))


def data():
    verify_data()
    df = load_quotes()
    v = list(monthly(df[(df.date >= 20230101) & (df.date < 20250101)]))
    t = list(monthly(df[df.date >= 20250101]))

    def groups(books):
        return [
            q for c in CASES for day, b in books if (q := split(day, b, c)) is not None
        ]

    test = [f for f, _ in paper()] + groups(t)
    val = groups(v)
    if (
        len(set(map(key, test))) != 1319
        or len(test) != 1319
        or sum(len(f.test.k) for f in test) != 72094
    ):
        raise RuntimeError("Echantillon 1.0.0 incompatible")
    return df, val, test


def pool_map(fun, jobs, workers, label, cache=None, quiet=False):
    # Each completed day can be resumed independently. No pickle file is read.
    out = {}
    with tqdm(
        total=len(jobs), desc=label, unit="lot", disable=quiet, dynamic_ncols=True
    ) as bar:
        pending = {}
        for k, v in jobs.items():
            file = cache / (k + ".json") if cache else None
            if file and file.is_file():
                out[k] = read(file)
                bar.update()
            else:
                pending[k] = v
        if pending:
            with ProcessPoolExecutor(
                workers, mp_context=mp.get_context("spawn")
            ) as pool:
                handles = {pool.submit(fun, v): k for k, v in pending.items()}
                for fut in as_completed(handles):
                    k = handles[fut]
                    try:
                        out[k] = fut.result()
                    except Exception as exc:
                        raise RuntimeError(f"{label} {k}: {exc}") from exc
                    if cache:
                        dump(cache / (k + ".json"), out[k])
                    bar.update()
    return {k: out[k] for k in jobs}
