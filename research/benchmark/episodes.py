"""Sept masques d'origine et deux épisodes temporels. Aucun signal de prix futur."""

from dataclasses import replace
from fractions import Fraction
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
from tqdm import tqdm
from better_dupire.market import DATA, paper, openings
from better_dupire.prior import observations
from better_dupire.regime import Transition
from origin.selection import training_curve, choose_strength
from origin.terminal import fit_terminal, TerminalLaw
from origin.temporal import AtomicDynamics, Filter
from origin.lift import lift
import regimes
import blend


def opening_slice(b, selection, engine):
    # Cold start for every independent protocol, and only one expiry at the opening.
    mask = "sparse" if len(np.unique(b.k)) == 5 else "distributed"
    config = selection["v2"][mask]["all"]
    s, _, _ = blend.fit_day(
        [b], [observations(b, engine)], config, selection["prior"], engine, {}
    )
    return s[0]


def time_filter(b, strikes):
    visible = regimes.pairs(SimpleNamespace(case="opening", day=0, train=b), {})
    _, d, f = training_curve(visible)
    if max(abs(d - b.d), abs(f - b.f)) > 1e-8:
        raise ArithmeticError("Portage initial incorrect")
    strength, _ = choose_strength(visible)
    law = fit_terminal(visible, d, f, strength)
    atm = min((float(p.k) for p in visible), key=lambda x: abs(x - f))
    _, split = lift(law, atm, informativeness=0.0, regime_strength=0.8)
    components = []
    for rows in (split[::2], split[1::2]):
        mass = rows.sum(axis=0)
        component = TerminalLaw(law.atoms, mass / mass.sum(), d, f, {})
        components.append(AtomicDynamics(component, strikes))
    return Filter(components)


def extra(selection, engine, quiet=False):
    masks = []
    for fold, ref in tqdm(
        list(paper()), desc="Rejeu du papier", unit="masque", disable=quiet
    ):
        b = fold.train
        fixed = (b.d, b.f) if fold.case == "p2_shared_carry" else (None, None)
        job = (regimes.pairs(fold, {}), *fixed, fold.test.k, fold.test.cp)
        row = regimes.strict(job)
        if row["status"] != "ok":
            raise ArithmeticError(str(row))
        sl = opening_slice(b, selection, engine)
        masks.append(
            ref[["protocol", "contract", "strike", "side", "bid", "ask"]].assign(
                Regime_original=row["pts"],
                ref_archive=ref["regime"],
                Dupire_v2=sl.price(fold.test.k, fold.test.cp),
            )
        )
    initial = pd.concat(masks, ignore_index=True)
    later = pd.read_csv(DATA / "later.csv", float_precision="round_trip")
    later["Regime_original"] = np.nan
    later["Dupire_v2"] = np.nan
    for start, b in tqdm(
        openings().items(),
        desc="Filtre original et EDP V2",
        unit="episode",
        disable=quiet,
    ):
        first = date.fromisoformat(start)
        days = round(365 * b.t)
        # Quote at 13:45, expiry at 13:30. Use a 15-minute clock for the PDE.
        ticks = days * 96 - 1
        sl = opening_slice(replace(b, t=ticks / (96 * 365)), selection, engine)
        # Transition evaluates the field in dimensionless time u. One synthetic day
        # here is a quarter hour. Calendar days are used in the fit above.
        lv = Transition(replace(sl, t=ticks / 365), nodes=1001, steps_per_day=2)
        episode = later[later.date.str.startswith(start[:7])]
        strikes = np.unique(episode.strike.to_numpy(dtype=float))
        if len(np.intersect1d(strikes, b.k)):
            raise ValueError("Strike initial en test")
        filt = time_filter(b, strikes)
        for day, g in episode.groupby("date", sort=True):
            dt = (date.fromisoformat(day) - first).days
            if (
                g.forward_proxy.nunique() != 1
                or g.discount.nunique() != 1
                or not 0 < dt < days
            ):
                raise ValueError("Jour incoherent")
            f, d = float(g.forward_proxy.iloc[0]), float(g.discount.iloc[0])
            t = 1 - float(Fraction(ticks - dt * 96, 96 * 365)) / float(
                Fraction(ticks, 96 * 365)
            )
            if abs(b.d ** (1 - t) - d) > 1e-12:
                raise ValueError("Actualisation incompatible avec l horloge")
            filt.observe(f, t)
            k = g.strike.to_numpy()
            cp = np.where(g.side == "C", 1, -1)
            j = 2 * np.searchsorted(strikes, k) + (cp < 0)
            later.loc[g.index, "Regime_original"] = d * filt.marks()[j]
            later.loc[g.index, "Dupire_v2"] = lv.price(96 * dt, f, d, k, cp)
    later = later.rename(columns={"regime_price": "ref_archive"}).drop(
        columns=["p2_price", "bass_price"]
    )
    if (
        len(initial) != 1120
        or len(later) != 878
        or initial.duplicated(["protocol", "contract"]).any()
        or later.duplicated(["date", "contract"]).any()
    ):
        raise ValueError("Population incomplete")
    for frame in (initial, later):
        if not np.isfinite(
            frame[["Regime_original", "Dupire_v2", "ref_archive"]].to_numpy()
        ).all():
            raise ArithmeticError("Prix incomplets")
    return initial, later
