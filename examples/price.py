"""Fit a surface from the monthly TXO example and query it from Python."""

from pathlib import Path
import numpy as np
import pandas as pd
from better_dupire import Book, Engine, Surface, Config

table = pd.read_csv(Path(__file__).with_name("market.csv"))
books = []
for days, g in table.groupby("days"):
    books.append(
        Book(
            f=g.forward.iloc[0],
            d=g.discount.iloc[0],
            t=days / 365,
            k=g.strike,
            cp=g.side.map({"P": -1, "C": 1}),
            bid=g.bid,
            ask=g.ask,
        )
    )
# On this snapshot, use the first future as a proxy for S(0).
engine = Engine("cpu")  # Engine("cuda",0) for the first NVIDIA device
surface = Surface.calibrate(
    books, spot=38946.5, engine=engine, config=Config.selected("distributed")
)
k = np.array([37000.0, 38000.0, 39000.0, 40000.0])
print("Puts, 29 days", surface.price(29 / 365, k, cp=-1))
print("Local vol, 29 days", surface.local_vol(29 / 365, k))
print("Calls, 40 days", surface.price(40 / 365, k, cp=1))
