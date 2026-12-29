"""Pure benchmark computations. The CLI supplies progress and checkpointing."""

from datetime import date
import numpy as np
import pandas as pd
from .market import DATA, Book, openings, paper
from .model import fit, Surface
from .prior import observations, posterior
from .baselines import benchmarks, predict, empirical_svi
from .regime import Transition, RegimeFilter
from .bounds import price_bounds
from .scoring import frame


def baselines_for_day(job):
    seq, ah, prior = job
    return [
        dict(**benchmarks(obs, book, ah), SVI_hist=empirical_svi(obs, book, prior))
        for obs, book in seq
    ]


def collect_dates(folds):
    groups = {}
    for f in folds:
        groups.setdefault(f.day, []).append(f)
    return groups


def check_surface(day, case, surface):
    x = np.exp(np.linspace(-0.30, 0.30, 151))
    mass = mean = cal = butt = slope = 0.0
    previous = np.maximum(1 - x, 0)
    for j, sl in enumerate(surface.slices):
        mass = max(mass, abs(sl.p.sum() - 1))
        mean = max(mean, abs(sl.a @ sl.p - 1))
        for t in [(surface.times[j] + sl.t) * 0.5, sl.t]:
            f, d = surface.carry(t)
            c = surface.price(t, x * f) / (f * d)
            slopes = np.diff(c) / np.diff(x)
            slope = max(slope, slopes.max(), -1 - slopes.min())
            butt = max(butt, -np.diff(slopes).min())
            cal = max(cal, np.max(previous - c))
            previous = c
    if max(mass, mean, butt, slope, cal) > 1e-8:
        raise ArithmeticError(f"Static audit failed on {day}")
    return dict(
        date=day,
        case=case,
        maturities=len(surface.slices),
        mass_error=mass,
        mean_error=mean,
        max_calendar=cal,
        max_butterfly=butt,
        max_vertical=slope,
    )


def monthly_day(group, cfg, e, prior, ah, pool=None):
    obs = [observations(f.train, e) for f in group]
    args = ([(o, f.test) for o, f in zip(obs, group)], ah, prior)
    pending = pool.submit(baselines_for_day, args) if pool else None
    return (group, obs, args, pending)


def finish_day(job, cfg, e, prior):
    group, obs, args, pending = job
    nodes = []
    for f, o in zip(group, obs):
        nodes.append(fit(f.train, cfg, e, prior, nodes[-1] if nodes else None, o))
    # Spot is a carry interpolation proxy only, unused at quoted tenors.
    surface = Surface(nodes, nodes[0].f)
    audit = check_surface(group[0].day, group[0].case, surface)
    references = pending.result() if pending else baselines_for_day(args)
    parts = []
    for f, sl, ref, o in zip(group, nodes, references, obs):
        b = f.test
        pred = sl.price(b.k, b.cp)
        raw = predict(b, posterior(o, b.t, b.x, prior, cfg))
        parts.append(frame(f, dict(Dupire=pred, GP_raw=raw, **ref)))
    return parts, audit, surface


def paper_day(f, ref, cfg, e, prior, ah):
    o = observations(f.train, e)
    sl = fit(f.train, cfg, e, prior, obs=o)
    b = f.test
    pred = dict(
        Dupire=sl.price(b.k, b.cp),
        Regime_orig=ref.regime.to_numpy(),
        Bass_orig=ref.bass.to_numpy(),
        Smooth_orig=ref.p2.to_numpy(),
        SVI_hist=empirical_svi(o, b, prior),
        GP_raw=predict(b, posterior(o, b.t, b.x, prior, cfg)),
        **benchmarks(o, b, ah),
    )
    a = f.train
    train_error = np.abs(sl.price(a.k, a.cp) - a.mid)
    return frame(f, pred), dict(
        case=f.case,
        n=len(a.k),
        inside=int(sum(train_error <= a.half + 1.0e-5)),
        rmse=float(np.mean(train_error**2) ** 0.5),
        put_42000=float(sl.price(42000, -1)),
    )


def wing():
    f = next(f for f, g in paper() if f.case == "five_train_only")
    b = f.train
    result = {"five": price_bounds(b, 42000)}
    for key, k in [("plus_44200", 44200), ("all", np.inf)]:
        a = f.test.select(f.test.k <= k)
        c = Book(
            b.f,
            b.d,
            b.t,
            *[np.r_[getattr(b, j), getattr(a, j)] for j in ("k", "cp", "bid", "ask")],
        )
        result[key] = price_bounds(c, 42000)
    return result


def later(cfg, e, prior, nodes, steps, progress):
    h = pd.read_csv(DATA / "later.csv", float_precision="round_trip")
    audit = {}
    for start, b in openings().items():
        sl = fit(b, cfg, e, prior)
        plain = Transition(
            sl, nodes, steps, progress=lambda n: progress(n, start + " LV")
        )
        mix = RegimeFilter(
            sl,
            nodes=nodes,
            steps_per_day=steps,
            progress=lambda n: progress(n, start + " regimes"),
        )
        audit[start] = [m.roundtrip() for m in [plain, *mix.chains]]
        for day, z in h[h.date.str.startswith(start[:7])].groupby("date"):
            tm = (date.fromisoformat(day) - date.fromisoformat(start)).days
            F, D = z.forward_proxy.iloc[0], z.discount.iloc[0]
            k, cp = z.strike.values, np.where(z.side == "C", 1, -1)
            mix.observe(tm, F)
            h.loc[z.index, "Dupire"] = plain.price(tm, F, D, k, cp)
            h.loc[z.index, "Filtered"] = mix.price(D, k, cp)
            h.loc[z.index, "p_stress"] = mix.weights[1]
            progress(1, day)
    return h.rename(
        columns={
            "regime_price": "Regime_orig",
            "p2_price": "Smooth_orig",
            "bass_price": "Bass_orig",
        }
    ).assign(case="later"), audit
