"""Reprice a nine-day put after one observed close, at frozen carry."""

from better_dupire import Engine, RegimeFilter, fit, price_bounds
from better_dupire.market import openings

book = openings()["2026-10-07"]
sl = fit(book, engine=Engine("cpu"))
print("Initial theoretical put", sl.price(42000, -1))
print("Admissible interval", price_bounds(book, 42000, -1))
model = RegimeFilter(sl)
print(
    "Posterior calm / stress",
    model.observe(day=1, forward=49288.28518499656, signal_lr=1.0),
)
print("Day 1 put", model.price(discount=0.9988889725516871, k=49800.0, cp=-1))
