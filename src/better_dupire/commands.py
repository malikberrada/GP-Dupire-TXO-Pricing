"""Standalone operations on custom CSV books and saved term structures."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from tqdm import tqdm
from . import Engine, Surface, Book, fit


def add_commands(sub, positive):
    value = sub.add_parser(
        "price", help="Prix et volatilite locale pour une surface sauvegardee"
    )
    value.add_argument("--surface", type=Path, required=True)
    value.add_argument("--days", type=positive, required=True)
    value.add_argument("--strike", type=float, required=True, nargs="+")
    value.add_argument("--side", choices=["C", "P"], default="P")
    calibrate = sub.add_parser(
        "calibrate", help="Calibrer des cotations personnalisees"
    )
    calibrate.add_argument("--csv", type=Path, required=True)
    calibrate.add_argument("--spot", type=float, required=True)
    calibrate.add_argument("--output", type=Path, required=True)
    bench = sub.add_parser("speed", help="Mesure du calcul de densite et des derivees")
    bench.add_argument("--size", type=positive, default=65536)
    bench.add_argument("--repeat", type=positive, default=5)
    for a in (value, calibrate, bench):
        a.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        a.add_argument("--gpu-id", type=int, default=0)


def operation(a):
    e = Engine(a.device, a.gpu_id)
    if a.cmd == "calibrate":
        t = pd.read_csv(a.csv)
        if (
            t.empty
            or t[["days", "forward", "discount", "strike", "side", "bid", "ask"]]
            .isna()
            .any()
            .any()
        ):
            raise ValueError("Empty CSV or missing data")
        if a.output.exists():
            raise FileExistsError(a.output)
        if "date" in t and t.date.nunique(dropna=False) != 1:
            raise ValueError("One valuation date per CSV")
        nodes = []
        for days, g in tqdm(t.groupby("days"), unit="echeance", desc="Calibration"):
            if g.forward.nunique() != 1 or g.discount.nunique() != 1:
                raise ValueError("One carry per maturity")
            b = Book(
                g.forward.iloc[0],
                g.discount.iloc[0],
                days / 365,
                g.strike,
                g.side.map(dict(C=1, P=-1)),
                g.bid,
                g.ask,
            )
            nodes.append(fit(b, engine=e, previous=nodes[-1] if nodes else None))
        surface = Surface(nodes, a.spot)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        surface.save(a.output)
        print(a.output)
    elif a.cmd == "price":
        surface = Surface.load(a.surface, e)
        t = a.days / 365
        f, d = surface.carry(t)
        k = np.asarray(a.strike)
        price = surface.price(t, k, 1 if a.side == "C" else -1)
        lv = surface.local_vol(t, k)
        print(
            pd.DataFrame(
                dict(
                    days=a.days,
                    forward=f,
                    discount=d,
                    side=a.side,
                    strike=k,
                    price=price,
                    local_vol=lv,
                )
            ).to_string(index=False)
        )
    else:
        witness = e.verify()
        from .market import openings

        sl = fit(openings()["2026-10-07"], engine=e)
        x = np.linspace(0.91, 1.09, a.size)
        u = np.linspace(0.25, 1.0, a.size)
        cpu = Engine()
        base = cpu.field(x, u, sl.a, sl.p, sl.h)
        arr = e.field(x, u, sl.a, sl.p, sl.h)
        np.testing.assert_allclose(base, arr, rtol=1e-9, atol=5e-12)
        stats = {}
        for backend in [cpu, e] if e.gpu else [cpu]:
            times = []
            for _ in tqdm(range(a.repeat), desc=backend.device):
                start = perf_counter()
                backend.field(x, u, sl.a, sl.p, sl.h)
                times.append(perf_counter() - start)
            stats[backend.device] = float(np.median(times))
        print(
            json.dumps(
                dict(
                    verify=witness,
                    queries=a.size,
                    components=len(sl.p),
                    median_seconds=stats,
                    speedup=stats["cpu"] / stats["cuda"] if e.gpu else None,
                ),
                indent=2,
            )
        )
