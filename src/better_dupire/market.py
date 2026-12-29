"""Visible books and evaluation targets are separated before any calibration."""

from dataclasses import dataclass
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd

DATA = Path(__file__).with_name("data")


def verify_data():
    files = json.loads((DATA / "manifest.json").read_text())["local"]
    for name, digest in files.items():
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Archive checksum mismatch for {name}")
    return len(files)


@dataclass
class Book:
    f: float
    d: float
    t: float
    k: np.ndarray
    cp: np.ndarray
    bid: np.ndarray
    ask: np.ndarray

    def __post_init__(self):
        for name in ("k", "cp", "bid", "ask"):
            setattr(
                self, name, np.asarray(getattr(self, name), dtype=float).reshape(-1)
            )
        if (
            min(self.f, self.d, self.t) <= 0
            or not np.isfinite([self.f, self.d, self.t]).all()
        ):
            raise ValueError("F, D and time must be positive")
        if len(
            set(len(v) for v in [self.k, self.cp, self.bid, self.ask])
        ) != 1 or not len(self.k):
            raise ValueError("Unequal column lengths or empty book")
        if (
            not np.isfinite([self.k, self.cp, self.bid, self.ask]).all()
            or (self.k <= 0).any()
            or (np.abs(self.cp) != 1).any()
            or (self.ask < self.bid).any()
            or (self.bid < 0).any()
        ):
            raise ValueError("Invalid quote, strike or option sign")

    def select(self, idx):
        return Book(
            self.f,
            self.d,
            self.t,
            self.k[idx],
            self.cp[idx],
            self.bid[idx],
            self.ask[idx],
        )

    @property
    def x(self):
        return self.k / self.f

    @property
    def mid(self):
        return (self.bid + self.ask) * 0.5

    @property
    def half(self):
        return (self.ask - self.bid) * 0.5

    @property
    def intrinsic(self):
        return self.d * np.maximum(self.cp * (self.f - self.k), 0.0)

    @property
    def y(self):
        return (self.mid - self.intrinsic) / (self.d * self.f)


@dataclass
class Fold:
    day: int
    case: str
    train: Book
    test: Book

    def __post_init__(self):
        if np.intersect1d(self.train.k, self.test.k).size:
            raise ValueError("Strike leakage")


def load_quotes():
    return pd.concat(
        [pd.read_csv(DATA / n) for n in ["txo.csv.gz", "december.csv.gz"]],
        ignore_index=True,
    )


def monthly(df, rate=0.0125):
    f = (df.fb + df.fa) / 2
    x = df.K / f
    mid = (df.ask + df.bid) / 2
    q = df[
        (df.cp * (df.K - f) >= 0)
        & (df.days >= 4)
        & (df.days <= 95)
        & (df.bid > 0)
        & (df.ask >= df.bid)
        & (df.fa >= df.fb)
        & (df.fb > 0)
        & (x > 0.73)
        & (x < 1.30)
        & (mid >= 2)
        & ((df.ask - df.bid) <= 0.20 * mid)
    ]
    cols = ["date", "days", "K", "cp", "bid", "ask", "fb", "fa"]
    a = (
        q.sort_values(["date", "days", "K", "cp"])[cols]
        .drop_duplicates(["date", "days", "K"])
        .to_numpy()
    )
    if not len(a):
        return
    for h in np.split(a, np.flatnonzero(np.any(np.diff(a[:, :2], axis=0), axis=1)) + 1):
        if len(h) < 15:
            continue
        day, days = h[0, :2]
        f = (h[0, 6] + h[0, 7]) / 2.0
        if not np.all(h[:, 6:] == h[0, 6:]):
            raise ValueError("Inconsistent future")
        if not h[0, 2] < f < h[-1, 2]:
            continue
        yield int(day), Book(f, np.exp(-rate * days / 365), days / 365, *h[:, 2:6].T)


def split(day, b, case="distributed"):
    n = len(b.k)
    if case == "distributed":
        ids = np.unique(np.r_[0:n:4, n - 1])
    elif case == "sparse":
        ids = np.unique(
            np.abs(b.x[:, None] - np.array([0.98, 0.99, 1.0, 1.01, 1.02])).argmin(0)
        )
    else:
        raise ValueError(case)
    if len(ids) < 5 or len(ids) == n:
        return None
    train = np.zeros(n, dtype=bool)
    train[ids] = True
    return Fold(day, case, b.select(train), b.select(~train))


def from_frame(df, carry, days=9):
    return Book(
        carry["forward"],
        carry["discount"],
        days / 365,
        df.strike.to_numpy(),
        df.side.map(dict(C=1, P=-1)).to_numpy(),
        df.bid.to_numpy(),
        df.ask.to_numpy(),
    )


def paper():
    m = pd.read_csv(DATA / "paper.csv", float_precision="round_trip")
    carry = json.loads((DATA / "carry.json").read_text())
    for name, g in m.groupby("protocol", sort=False):
        tr, te = [g[g.role == label] for label in ["train", "test"]]
        yield (
            Fold(
                20261007, name, from_frame(tr, carry[name]), from_frame(te, carry[name])
            ),
            te,
        )


def openings():
    a = next(obj.train for obj, _ in paper() if obj.case == "five_train_only")
    b = from_frame(
        pd.read_csv(DATA / "nov.csv"),
        json.loads((DATA / "carry.json").read_text())["nov"],
    )
    return {"2026-10-07": a, "2026-11-04": b}
