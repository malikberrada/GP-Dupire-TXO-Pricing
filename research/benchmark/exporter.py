"""Fit and export fresh states on either backend. No existing fitted comparator enters an optimizer."""

from __future__ import annotations

import gzip
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from ajustements import MODELS, SCHEMA, book_key, fit_one, reprice
from better_dupire import Engine, fit
from better_dupire.market import DATA, load_quotes, monthly, paper, split, verify_data
from better_dupire.optimize import select
from better_dupire.prior import learn, observations
from better_dupire.progress import save_csv, write_json
from common import read, sha
from tqdm import tqdm


def folds(df):
    for f, _ in paper():
        yield "paper", f
    books = list(monthly(df[df.date >= 20250101]))
    for case in ("distributed", "sparse"):
        for day, b in books:
            f = split(day, b, case)
            if f is not None:
                yield "monthly", f


def cfgs(raw):
    """Select the minimizer from the local validation tables. Never import package presets."""
    result = {}
    for case in ("distributed", "sparse"):
        rows = pd.read_csv(raw / f"validation_{case}.csv", float_precision="round_trip")
        if len(rows) != 25 or not np.isfinite(rows.to_numpy()).all():
            raise ValueError("Validation incomplete")
        result[case] = select(rows.to_dict("records"))
    if {k: c.to_dict() for k, c in result.items()} != read(raw / "selected.json"):
        raise ValueError("Parametres incompatibles avec les scores natifs")
    return result


def validate_repricing(raw, jobs, states, local, show):
    # Read target price columns only after all solvers have returned.
    tables = {
        "paper": pd.read_csv(raw / "paper_prices.csv", float_precision="round_trip"),
        "monthly": pd.read_csv(
            raw / "monthly_prices.csv.gz", float_precision="round_trip"
        ),
    }
    ids = {
        s: df.groupby(["case", "date", "days"], sort=False).indices
        for s, df in tables.items()
    }
    stats = []
    for key, (source, f) in tqdm(
        jobs.items(), desc="Controle des courbes", unit="carnet", disable=not show
    ):
        p, curve, status, nfev, choice = states[key]
        b = f.test
        ix = ids[source].pop((f.case, f.day, round(b.t * 365)))
        frame = tables[source].iloc[ix]
        for field in ("k", "cp", "bid", "ask"):
            if not np.array_equal(getattr(b, field), frame[field].to_numpy()):
                raise ValueError(f"Carnet non reconnu: {key}")
        if not (frame.f == b.f).all() or (frame.d - b.d).abs().max() > 1e-13:
            raise ValueError(f"Portage non reconnu: {key}")
        values = reprice(b.k, b.cp, b.f, b.d, p, curve)
        values["Dupire"] = local[key]
        row = dict(
            key=key,
            source=source,
            case=f.case,
            date=f.day,
            days=round(365 * b.t),
            visible_strikes=len(np.unique(f.train.k)),
            n_test=len(ix),
            ah_method=int(choice),
        )
        for j, m in enumerate(MODELS[:3]):
            row[m + "_status"] = int(status[j])
            row[m + "_nfev"] = int(nfev[j])
            row[m + "_at_limit"] = bool(status[j] == 0)
        for m, x in values.items():
            delta = np.abs(x - frame[m].to_numpy())
            if not np.isfinite(delta).all():
                raise ValueError(f"Ecart non fini: {key} {m}")
            row[m + "_max_abs"] = float(delta.max())
            row[m + "_outside"] = int((delta > 1e-5).sum())
        stats.append(row)
    if any(ids.values()):
        raise ValueError("Carnets non controles")
    return pd.DataFrame(stats)


def export(raw, dst, gpu_id, workers, show=True, backend="cpu"):
    meta, proto = read(raw / "run.json"), read(raw / "protocol.json")
    if (
        proto["mode"] != "full"
        or proto["device"] != backend
        or proto["gpu_id"] != gpu_id
        or proto["no_ah"]
        or read(raw / "status.json")["status"] != "complete"
    ):
        raise ValueError("Protocole natif incompatible")
    verify_data()
    if sha(DATA / "manifest.json") != proto["data"]:
        raise ValueError("Jeu de donnees different")
    engine = Engine(backend, gpu_id)
    device = engine.verify()
    if device["device"] != meta["native"]["device"]:
        raise ValueError("Le moteur differe du calcul natif")
    configs = cfgs(raw)
    df = load_quotes()
    prior = learn(
        list(monthly(df[df.date < 20230101])),
        engine,
        lambda it: tqdm(
            it, desc="Reestimation 2018-2022", unit="carnet", disable=not show
        ),
    )
    jobs = {}
    for src, f in folds(df):
        key = book_key(src, f.case, f.day, f.train)
        if key in jobs:
            raise ValueError("Carnet duplique")
        jobs[key] = (src, f)
    if len(jobs) != 1319:
        raise ValueError("Echantillon incomplet")
    states, local, slices = {}, {}, {}
    prev = None
    group = None
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn")
    ) as pool:
        pending = {}
        for key, (src, f) in tqdm(
            jobs.items(), desc="Dupire / IV " + backend, unit="carnet", disable=not show
        ):
            b = f.train
            obs = observations(b, engine)
            # Workers receive only training data. No strike or quote from the holdout.
            pending[pool.submit(fit_one, obs, b.t, b.d, b.f, prior)] = key
            token = (src, f.case, f.day)
            if token != group:
                prev = None
            group = token
            case = (
                f.case
                if src == "monthly"
                else ("sparse" if len(b.k) == 10 else "distributed")
            )
            prev = fit(b, configs[case], engine, prior, prev, obs)
            local[key] = prev.price(f.test.k, f.test.cp)
            slices[key] = prev.record()
        for task in tqdm(
            as_completed(pending),
            total=len(pending),
            desc="SSVI, SVI, SVI_hist, AH",
            unit="carnet",
            disable=not show,
        ):
            states[pending[task]] = task.result()
    stats = validate_repricing(raw, jobs, states, local, show)
    keys = sorted(jobs)
    params, curves, status, nfev, choice = map(
        np.asarray, zip(*(states[k] for k in keys))
    )
    if not np.isfinite(params).all() or not np.isfinite(curves).all():
        raise ValueError("Etat non fini")
    dst.mkdir(parents=True, exist_ok=True)
    temp = dst / "_windows.npz"
    with temp.open("wb") as stream:
        np.savez_compressed(
            stream,
            keys=np.array(keys),
            params=params,
            curves=curves,
            solver_status=status,
            evaluations=nfev,
            ah_method=choice,
        )
    with np.load(temp, allow_pickle=False) as z:
        if not np.array_equal(z["params"], params) or not np.array_equal(
            z["curves"], curves
        ):
            raise ValueError("Relecture impossible")
    os.replace(temp, dst / "windows.npz")
    with gzip.open(dst / "_dupire.json.gz", "wt", encoding="utf-8") as stream:
        json.dump(slices, stream, allow_nan=False, separators=(",", ":"))
    os.replace(dst / "_dupire.json.gz", dst / "dupire.json.gz")
    save_csv(stats, dst / "solveurs.csv")
    gap = {m: float(stats[m + "_max_abs"].max()) for m in (*MODELS, "Dupire")}
    report = dict(
        schema=SCHEMA,
        host=sys.platform,
        backend=backend,
        device=device["device"],
        books=len(keys),
        configurations={k: v.to_dict() for k, v in configs.items()},
        state_sha256=sha(dst / "windows.npz"),
        dupire_sha256=sha(dst / "dupire.json.gz"),
        status_by_model={
            m: dict(
                limit=int((status[:, j] == 0).sum()),
                errors=int((status[:, j] < 0).sum()),
            )
            for j, m in enumerate(MODELS[:3])
        },
        visible_only=True,
        n_test=int(stats.n_test.sum()),
        max_abs_vs_native=gap,
        repricing="PASS" if max(gap.values()) <= 1e-5 else "DIFF",
        scipy_all_success=bool((status > 0).all()),
    )
    write_json(dst / "bilan.json", report)
    print("Recalcul des prix avec les parametres locaux:", report["repricing"])
    print(
        "Plafonds atteints sur",
        len(keys),
        "carnets:",
        {m: r["limit"] for m, r in report["status_by_model"].items()},
    )
    return report
