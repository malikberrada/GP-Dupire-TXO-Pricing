"""Regenerate the README chart from the paired price comparison, without a plotting dependency."""

import argparse
import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reference/windows/paired/intervalles.csv"
TARGET = ROOT / "docs/matched.svg"
TEAL, BLUE = "#007367", "#2558a4"


def render():
    with SOURCE.open(encoding="utf-8-sig", newline="") as f:
        selected = [
            r
            for r in csv.DictReader(f)
            if r["design"] == "matched" and r["block"] == "20"
        ]
    rows = {(r["scope"], r["case"]): r for r in selected}
    if len(selected) != 6 or len(rows) != 6:
        raise ValueError("Unexpected interval table")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 944 378" role="img" aria-labelledby="title desc">',
        '<title id="title">Reduction in pricing RMSE against the original regime engine</title>',
        '<desc id="desc">Paired comparison using common option quotes and carry. Numbers give percentage reductions with Bonferroni intervals.</desc>',
        '<rect width="944" height="378" rx="12" fill="#f6f9fc"/>',
        '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#122d46">',
    ]

    def label(x, y, value, size=14, weight=400, color="#122d46", anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(value)}</text>'
        )

    def line(x1, y1, x2, y2, color="#d0dbe6", w=1):
        svg.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}"/>'
        )

    def axis(value):
        return round(235 + 4.4 * value, 2)

    label(25, 37, "RMSE reduction vs. the regime model", 22, 700)
    label(
        25,
        62,
        "Matched option pairs and carry   /   Windows reference",
        14,
        400,
        "#425a70",
    )
    label(919, 39, "Gain   [adjusted interval]", 15, 700, "#425a70", "end")
    for x in range(0, 101, 20):
        line(axis(x), 95, axis(x), 311)
        label(axis(x), 86, f"{x}%", 13, 400, "#425a70", "middle")
    for i, (scope, heading, count) in enumerate(
        [
            ("strict", "Strict", "833 books"),
            ("today", "Same day", "1,292 books"),
            ("full", "All routes", "1,312 books"),
        ]
    ):
        y = 116 + 74 * i
        if i:
            line(24, y - 24, 918, y - 24)
        label(25, y + 5, heading, 16, 700)
        label(25, y + 28, count, 12, 400, "#425a70")
        for j, (case, color) in enumerate([("distributed", BLUE), ("sparse", TEAL)]):
            h = y + 25 * j
            row = rows[scope, case]
            lo, mid, hi = (
                float(row[k]) for k in ("lo_bonf12", "gain_pct", "hi_bonf12")
            )
            if not 0 <= lo <= mid <= hi <= 100:
                raise ValueError("Check chart range")
            label(219, h + 5, case.title(), 13, 700, color, "end")
            line(axis(lo), h, axis(hi), h, color, 3)
            for z in (lo, hi):
                line(axis(z), h - 5, axis(z), h + 5, color, 2)
            svg.append(
                f'<circle cx="{axis(mid)}" cy="{h}" r="6" fill="{color}" stroke="#fff" stroke-width="1.5"/>'
            )
            label(
                918, h + 5, f"{mid:.2f}%   [{lo:.2f},  {hi:.2f}]", 15, 700, color, "end"
            )
    line(24, 319, 918, 319)
    label(
        25,
        342,
        "12,000 paired bootstrap draws   /   20-date blocks   /   95% family coverage target over 12 contrasts",
        13,
        400,
        "#425a70",
    )
    label(
        25,
        362,
        "The scopes overlap. All routes include 20 books that require an earlier calibration date.",
        13,
        400,
        "#425a70",
    )
    return "\n".join(svg + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = render().encode("utf-8")
    if args.check:
        if TARGET.read_bytes() != data:
            raise SystemExit("README figure differs from the paired table")
    else:
        TARGET.write_bytes(data)
