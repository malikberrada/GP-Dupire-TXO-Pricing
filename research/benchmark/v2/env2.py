"""Use the bundled research routines even if the first patch was never extracted."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))
from common import np, pd, dump, read, tag, key, sha, pool_map, CASES, tqdm, time, data
from better_dupire import Config, Engine, Surface
from better_dupire.prior import observations
from better_dupire.model import black_otm
from better_dupire.market import split, monthly, load_quotes, verify_data, DATA

__all__ = [
    "np",
    "pd",
    "dump",
    "read",
    "tag",
    "key",
    "sha",
    "pool_map",
    "CASES",
    "tqdm",
    "time",
    "data",
    "Config",
    "Engine",
    "Surface",
    "observations",
    "black_otm",
    "split",
    "monthly",
    "load_quotes",
    "verify_data",
    "DATA",
    "Path",
]
