"""Seconde implémentation du test calendaire. Lecture des chaînes décimales originales."""

import argparse
import csv
from decimal import Decimal as Q, getcontext
from collections import defaultdict
from io import StringIO
import gzip
from bisect import bisect_left
from pathlib import Path
from controle import Source, check
from tqdm import tqdm

getcontext().prec = 42


def records(buf):
    return csv.DictReader(StringIO(buf.decode("utf-8-sig")))


def key(r):
    return r["case"], r["date"], int(r["days"]), r["segment"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("j4", type=Path)
    parser.add_argument("resultats", type=Path)
    args = parser.parse_args()
    source = Source(args.j4, "empreintes.json")
    c = {key(r): r for r in records(source.get("calibrations.csv"))}
    cents = defaultdict(lambda: defaultdict(list))
    for r in records(gzip.decompress(source.get("prix.csv.gz"))):
        case, date, days, segment = key(r)
        cents[case, date][days].append(r)
    check(len(cents) == 844, "Masques et dates")
    models = ["Dupire_b3", "Dupire_commun", "Regime_recalibre"]
    prior = {
        (r["model"], r["case"], r["date"], int(r["near_days"]), int(r["far_days"])): r
        for r in records((args.resultats / "paires.csv").read_bytes())
    }
    done = 0
    for (case, date), surface in tqdm(
        cents.items(), desc="Contrôle décimal", unit="séance"
    ):
        for model in models:
            slices = {}
            for days, marks in surface.items():
                points = []
                carries = set()
                for r in marks:
                    par = c[key(r)]
                    if model == "Dupire_b3":
                        d, f = Q(r["d"]), Q(r["f"])
                    else:
                        d, f = (
                            Q(par["reval_d"] or par["d"]),
                            Q(par["reval_f"] or par["f"]),
                        )
                    carries.add((f, d))
                    k, px = Q(r["k"]), Q(r[model])
                    if Q(r["cp"]) < 0:
                        px += d * (f - k)
                    points.append((k / f, px / (d * f)))
                slices[days] = sorted(points) if len(carries) == 1 else None
            order = sorted(slices)
            for a, b in zip(order, order[1:]):
                r = prior[model, case, date, a, b]
                done += 1
                near, far = slices[a], slices[b]
                if near is None or far is None:
                    check(r["status"] == "portage_multiple", "Deux portages attendus")
                    continue
                diffs = []
                xs = [z[0] for z in far]
                for x, c0 in near:
                    if xs[0] <= x <= xs[-1]:
                        j = max(1, bisect_left(xs, x))
                        lo, y0 = far[j - 1]
                        hi, y1 = far[j]
                        diffs.append(
                            ((hi - lo) * c0 - (hi - x) * y0 - (x - lo) * y1) / (hi - lo)
                        )
                check(len(diffs) == int(r["tests"]), "Effectifs du test")
                check(
                    sum(v > Q("1e-10") for v in diffs) == int(r["violations"]),
                    "Incohérences",
                )
                if diffs:
                    check(
                        abs(max(diffs) - Q(r["max_gap"])) < Q("1e-12"),
                        "Maximum incohérent",
                    )
    check(len(prior) == done == 3 * 468, "Nombre de paires")
    print(
        "PASS", done, "lignes de paires contrôlées à 42 chiffres de précision interne."
    )


if __name__ == "__main__":
    main()
