"""Environment, immutable benchmark identification and quote isolation."""

import os
import sys
from pathlib import Path

for key in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
]:
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
VENDOR = HERE.parent / "benchmark"
SHARED_FILES = (
    "episodes.py",
    "origin/__init__.py",
    "origin/bass.py",
    "origin/finite.py",
    "origin/lift.py",
    "origin/selection.py",
    "origin/temporal.py",
    "origin/terminal.py",
    "regimes.py",
    "v2/blend.py",
    "v2/core/common.py",
    "v2/core/sanos.py",
    "v2/env2.py",
    "v2/experts.py",
    "v2/memory.py",
)
for q in (VENDOR, VENDOR / "v2", VENDOR / "v2" / "core"):
    sys.path.insert(0, str(q))
import hashlib
from datetime import datetime, timedelta
from dataclasses import dataclass
from fractions import Fraction
from collections import defaultdict
import numpy as np
import pandas as pd
from better_dupire.market import monthly, split, load_quotes, verify_data, Book
from origin.selection import Book as Leg, Pair, books, training_curve, STRENGTHS
from origin.terminal import fit_terminal, TerminalLaw, Infeasible
from common import dump, read, sha
import regimes

CORE = {
    "episodes.py": "705cd6a9bceb0bc0d20f3a86e4c5fcb48b443fea07f428f7ce0cff3158674838",
    "origin/finite.py": "9ddf7598fd807422bb7eb87e6b01ceb3e77e70bd68520cf63643a27fddc85885",
    "origin/terminal.py": "80cc148f51d04a54790995de5a77031097732b16e2bbeb1ecbfb009e2459ff3a",
    "origin/selection.py": "6f85d4517836e89e0d706ae05fe89197bcc64d4bbfc606228f986468121ef71d",
    "origin/temporal.py": "05f2101239ffea53cdee75e083ca4d127ed0bc104f1088071b1c33c462a191a8",
    "origin/lift.py": "45c64847be8cd705628fc920ba28b4237f1a20fab171ea330ec0c81ca2b93092",
    "origin/bass.py": "b1d4cbf502f7ec18fcc1f3009ddc13f957e30650cf2054f93f8bb28e4c500ed0",
    "regimes.py": "5db03780da6dcabcfe19b8d98ed0409fc0472e5a9a52ce03c6e3479e657f1c4c",
}
KEY = ["case", "date", "days"]
IX = KEY + ["k", "cp"]
CASES = ["distributed", "sparse"]


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def moment(t):
    return datetime.strptime(str(int(t)), "%Y%m%d").date()


def distance(t, t0):
    return (moment(t) - moment(t0)).days


def expiration(t, n):
    return int((moment(t) + timedelta(days=int(n))).strftime("%Y%m%d"))


def fingerprint():
    for k, v in CORE.items():
        require(sha(VENDOR / k) == v, "Moteur modifié " + k)
    verify_data()
    return hashlib.sha256(
        "".join(sha(f) for f in (VENDOR / name for name in SHARED_FILES)).encode()
    ).hexdigest()


@dataclass(frozen=True)
class Plan:
    case: str
    date: int
    days: int
    expiry: int
    visible: tuple
    k: tuple
    cp: tuple
    f: float

    @property
    def key(self):
        return (self.case, self.date, self.days)

    @property
    def tag(self):
        return "_".join(map(str, self.key))

    def target(self):
        return np.array(self.k, dtype=float), np.array(self.cp, dtype=float)


def panels():
    df = load_quotes()
    plans = {}
    truth = []
    for day, b in monthly(df[df.date >= 20250101]):
        for case in CASES:
            f = split(day, b, case)
            if f is None:
                continue
            days = round(b.t * 365)
            z = Plan(
                case,
                day,
                days,
                expiration(day, days),
                tuple(map(float, f.train.k)),
                tuple(map(float, f.test.k)),
                tuple(map(int, f.test.cp)),
                float(b.f),
            )
            require(
                z.key not in plans and not set(z.k) & set(z.visible), "Masque invalide"
            )
            plans[z.key] = z
            truth.extend(
                [
                    (*z.key, k, cp, bid, ask, b.f, b.d)
                    for k, cp, bid, ask in zip(z.k, z.cp, f.test.bid, f.test.ask)
                ]
            )
    m = pd.DataFrame(truth, columns=IX + ["bid", "ask", "f", "d"])
    require(
        len(plans) == 1312 and len(m) == 70974 and not m.duplicated(IX).any(),
        "Population TXO différente",
    )
    return df, plans, m


def paired_data(df):
    # Keep both original sides only. A tuple stores the original bid and ask of each side.
    raw = df.loc[
        df.date >= 20240101,
        ["date", "expiry", "days", "K", "cp", "bid", "ask", "fb", "fa"],
    ]
    require(not raw.duplicated(["date", "expiry", "K", "cp"]).any(), "Jambe dupliquée")
    a = raw[raw.cp == 1].merge(
        raw[raw.cp == -1],
        on=["date", "expiry", "days", "K"],
        suffixes=("_c", "_p"),
        validate="1:1",
    )
    require(
        (a.bid_c > 0).all()
        and (a.bid_p > 0).all()
        and (a.bid_c <= a.ask_c).all()
        and (a.bid_p <= a.ask_p).all(),
        "Paire invalide",
    )
    chain = defaultdict(dict)
    for t, e, k, cb, ca, pb, pa in a[
        ["date", "expiry", "K", "bid_c", "ask_c", "bid_p", "ask_p"]
    ].itertuples(index=False, name=None):
        chain[(int(t), int(e))][float(k)] = (float(cb), float(ca), float(pb), float(pa))
    track = defaultdict(dict)
    for t, e, n, bid, ask in (
        raw[["date", "expiry", "days", "fb", "fa"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    ):
        require(
            bid > 0
            and ask >= bid
            and int(t) not in track[e]
            and int(e) == expiration(t, n),
            "Future ou échéance incohérent",
        )
        track[int(e)][int(t)] = float(bid + ask) / 2
    return dict(chain), dict(track)


def eligible(plan, chain, day, previous=None):
    require(day <= plan.date, "Lecture future")
    ban = (
        set(plan.k)
        if day == plan.date
        else set(previous.k if previous is not None else ())
    )
    if previous is not None:
        require(
            previous.case == plan.case
            and previous.date == day
            and previous.expiry == plan.expiry,
            "Masque historique erroné",
        )
    return {k: v for k, v in chain.get((day, plan.expiry), {}).items() if k not in ban}


def original_pairs(store, strikes):
    out = []
    for k in sorted(strikes):
        x = Fraction(str(float(k)))
        cb, ca, pb, pa = (Fraction(str(v)) for v in store[k])
        out.append(Pair(x, Leg("1", x, cb, ca), Leg("-1", x, pb, pa)))
    return out


def book(q, discount, forward, tau):
    bid, ask = books(q)
    return Book(
        forward,
        discount,
        tau,
        np.repeat([float(x.k) for x in q], 2),
        np.tile([1, -1], len(q)),
        bid.ravel(),
        ask.ravel(),
    )


def candidate(store, ks, targets):
    if len(ks) < 3:
        return {"status": "less_than_three_pairs"}
    q = original_pairs(store, ks)
    job = (q, None, None, *targets)
    r = regimes.strict(job)
    if r["status"].endswith("_numerical"):
        first = r["status"]
        r = regimes.retry(job)
        r.update(retry=True, first_status=first)
    return r


def direct_job(z, store):
    strikes = sorted(set(z.visible) & store.keys())
    return candidate(store, strikes, z.target())
