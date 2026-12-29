"""Validations after the stopwatch stops. No timing ratio without paired valid prices."""

import json
import hashlib
from pathlib import Path
import os
import platform
import sys
from importlib.metadata import version
import numpy as np
import pandas as pd
from better_dupire import __version__
from better_dupire.progress import write_json
from better_dupire.market import DATA
from pipeline import HERE, PHASES, VARS

TOL = 1e-5
FILES = {
    "mensuel.csv.gz": (
        ["case", "date", "days", "k", "cp"],
        [
            "Dupire_v2",
            "Regime_original",
            "Regime_disponible",
            "Regime_parite",
            "Regime_complet",
        ],
        70974,
    ),
    "papier.csv": (["protocol", "contract"], ["Dupire_v2", "Regime_original"], 1120),
    "temporel.csv": (["date", "contract"], ["Dupire_v2", "Regime_original"], 878),
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def manifest():
    h = hashlib.sha256()
    for p in sorted(HERE.rglob("*.py")):
        h.update(p.relative_to(HERE).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def setup(args, hw):
    import better_dupire

    bd = Path(better_dupire.__file__).parent
    modules = [
        "numpy",
        "scipy",
        "pandas",
        "quadprog",
        "QuantLib",
        "tqdm",
        "threadpoolctl",
    ]
    if "cuda" in hw:
        modules.append("nvidia-cuda-nvrtc-cu12")
    return dict(
        version=__version__,
        system=platform.platform(),
        python=sys.version,
        cpu=platform.processor() or platform.machine(),
        logical_cpus=os.cpu_count(),
        host_id=hashlib.sha256(platform.node().encode()).hexdigest(),
        packages={p: version(p) for p in modules},
        gpu_id=args.gpu_id,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        engines=hw,
        workers=args.workers,
        repeat=args.repeat,
        order=args.first,
        devices=args.devices,
        quiet=args.quiet,
        threads={k: 1 for k in VARS},
        patch=manifest(),
        data=digest(DATA / "manifest.json"),
        native=digest(bd / ("libdupire.dll" if os.name == "nt" else "libdupire.so")),
        engine=digest(bd / "engine.py"),
        kernels=digest(bd / "native" / "math.cu"),
        pricing_tolerance=TOL,
        full_bootstrap=3000,
        v2_bootstrap=12000,
    )


def verify_calls(counter, dev, phase):
    c = counter["count"]
    for field in ("basis", "implied", "field"):
        # Extra cpu_field calls in Engine.verify use the C++ reference.
        check(
            c.get(dev + "_" + field, 0) > 0,
            f"Appels {dev} {field} absents dans {phase}",
        )
    if dev == "cpu":
        check(
            not any(k.startswith("cuda_") and count for k, count in c.items()),
            "Appels CUDA en mode CPU",
        )
    else:
        check(
            c.get("cpu_basis", 0) == c.get("cpu_implied", 0) == 0
            and c.get("cpu_field", 0) <= 1,
            "Repli CPU imprevu",
        )
    return sum(n for k, n in c.items() if k.startswith(dev + "_"))


def inspect_trial(folder, dev, workers, gpu_id):
    t = read(folder / "horloge.json")
    check(
        t["device"] == dev and t["workers"] == workers and t["gpu_id"] == gpu_id,
        "Moteur ou parametres differents",
    )
    times = t["stages_s"]
    check(
        set(times) == set(PHASES)
        and min(times.values()) > 0
        and sum(times.values()) <= t["wall_s"] + 1e-6,
        "Horloge incomplete",
    )
    native = folder / "native"
    raw = read(native / "run.json")
    cfg = read(native / "protocol.json")
    criteria = dict(
        mode="full",
        device=dev,
        gpu_id=gpu_id,
        version="1.0.0",
        no_ah=False,
        bootstrap=3000,
        seed=7761918,
        block=20,
        nodes=1001,
        steps_per_day=16,
        data=digest(DATA / "manifest.json"),
    )
    check(
        all(cfg.get(k) == v for k, v in criteria.items())
        and raw["raw_quotes"] == 499017
        and raw["workers"] == workers
        and read(native / "status.json")["status"] == "complete",
        "Protocole full incorrect",
    )
    curves = read(folder / "courbes" / "bilan.json")
    check(
        curves["backend"] == dev
        and curves["repricing"] == "PASS"
        and curves["books"] == 1319,
        "Export incomplet",
    )
    v = read(folder / "v2" / "run.json")
    check(
        v["completed"]
        and v["windows_export"]
        and not v["resume"]
        and v["workers"] == workers,
        "Etude V2 invalide",
    )
    sig = read(folder / "v2" / "signature.json")
    check(
        sig["device"] == dev
        and sig["gpu_id"] == gpu_id
        and sig["state"] == curves["state_sha256"]
        and all(digest(native / f) == s for f, s in sig["files"].items()),
        "V2 non reliee au calcul natif",
    )
    for f, s in v["files"].items():
        check(
            Path(f).name == f and digest(folder / "v2" / f) == s,
            "Empreinte V2 incorrecte",
        )
    r = read(folder / "comparaison" / "bilan.json")
    check(
        r["books"] == 1312
        and r["complete"] == r["monthly"] == 70974
        and r["paper"] == 1120
        and r["later"] == 878
        and r["drift_v2"] <= TOL
        and r["sha_predictions"] == v["files"]["predictions.csv.gz"]
        and r["sha_selection"] == v["files"]["selection.json"]
        and r["supplemental_quotes"] is None,
        "Comparaison ou couverture incorrecte",
    )
    name = raw["native"]["device"]
    check(
        name == curves["device"] == v["engine"]["device"] == r["device"]["device"]
        and (name == "cpu") == (dev == "cpu"),
        "Changement de moteur",
    )
    calls = 0
    details = []
    for phase in PHASES:
        ctr = read(folder / phase / "calls.json")
        calls += verify_calls(ctr, dev, phase)
        for k, count in ctr["count"].items():
            details.append(
                dict(
                    phase=phase,
                    operation=k,
                    count=count,
                    host_s=ctr["host_seconds"][k],
                    input_bytes=ctr["in_bytes"][k],
                    output_bytes=ctr["out_bytes"][k],
                )
            )
    return (
        dict(
            device=dev,
            device_name=name,
            workers=workers,
            wall_s=t["wall_s"],
            through_v2_s=t["through_v2_s"],
            **{k + "_s": times[k] for k in PHASES},
            native_calls=calls,
            archive_pass=r["archive_match_1e5"],
            strict=r["strict"],
            available=r["available"],
            monthly=r["complete"],
            paper=r["paper"],
            later=r["later"],
        ),
        details,
    )


def compare_files(left, right):
    rows = []
    for fn, (keys, models, n) in FILES.items():

        def load(p, fn=fn, n=n, keys=keys):
            df = pd.read_csv(p / "comparaison" / fn, float_precision="round_trip")
            check(len(df) == n, "Population modifiee")
            return df.set_index(keys, verify_integrity=True).sort_index()

        a, b = load(left), load(right)
        check(a.index.equals(b.index), "Identifiants differents " + fn)
        for col in (
            "bid",
            "ask",
            "f",
            "d",
            "strike",
            "side",
            "forward_proxy",
            "discount",
            "route",
        ):
            if col in a:
                check(
                    np.array_equal(a[col].values, b[col].values),
                    "Ecart " + col + " " + fn,
                )
        for col in models:
            x, y = a[col].to_numpy(), b[col].to_numpy()
            mask = np.isfinite(x)
            check(
                np.array_equal(mask, np.isfinite(y)) and not np.isinf([x, y]).any(),
                "Ecart de couverture " + col,
            )
            if (
                col not in ("Regime_original", "Regime_disponible")
                or fn != "mensuel.csv.gz"
            ):
                check(mask.all(), "Prix manquants " + col)
            z = abs(x[mask] - y[mask])
            check(len(z) > 0, "Aucun prix comparable")
            rows.append(
                dict(
                    file=fn,
                    model=col,
                    prices=int(mask.sum()),
                    max_abs=float(z.max()),
                    outside=int((z > TOL).sum()),
                    tol=TOL,
                )
            )
    return rows


def seal(folder):
    # Fingerprint the exports after timing, before allowing resumption.
    return {
        str(f.relative_to(folder).as_posix()): digest(f)
        for f in sorted(folder.rglob("*"))
        if f.is_file()
        and f.name != "validated.json"
        and not {"cache", "checkpoints"}.intersection(f.relative_to(folder).parts)
    }


def speed(rows):
    df = pd.DataFrame(rows)
    result = []
    for field in ["wall_s", "through_v2_s", *[k + "_s" for k in PHASES]]:
        piv = df.pivot(index="pair", columns="device", values=field)
        check(
            set(piv.columns) == {"cpu", "cuda"}
            and np.isfinite(piv.values).all()
            and (piv.values > 0).all(),
            "Temps non apparies",
        )
        ratio = piv.cpu / piv.cuda
        result.append(
            dict(
                metric=field,
                pairs=len(piv),
                cpu_median_s=piv.cpu.median(),
                cuda_median_s=piv.cuda.median(),
                paired_speedup_median=ratio.median(),
                paired_min=ratio.min(),
                paired_max=ratio.max(),
                median_time_saved_pct=(100 * (1 - piv.cuda / piv.cpu)).median(),
                cuda_faster=int((ratio > 1).sum()),
            )
        )
    return pd.DataFrame(result)


def summary(root, rows, logs, comparisons, finished):
    pd.DataFrame(rows).to_csv(root / "temps.csv", index=False)
    pd.DataFrame(logs).to_csv(root / "appels.csv", index=False)
    if comparisons:
        pd.DataFrame(comparisons).to_csv(root / "ecarts.csv", index=False)
    ok = all(not item["outside"] for item in comparisons) and all(
        r["archive_pass"] for r in rows
    )
    both = {r["device"] for r in rows} == {"cpu", "cuda"}
    result = dict(
        finished=finished, valid=ok, runs=len(rows), tolerance=TOL, speedup=None
    )
    if finished:
        stat = (
            pd.DataFrame(rows)
            .groupby("device")["wall_s"]
            .agg(["count", "median", "min", "max", "std"])
        )
        print("\nTemps complets en secondes\n" + stat.round(3).to_string(), flush=True)
        if both and ok:
            gains = speed(rows)
            gains.to_csv(root / "acceleration.csv", index=False)
            x = float(gains.iloc[0].paired_speedup_median)
            result["speedup"] = x
            print(gains.round(4).to_string(index=False))
            print(
                f"Rapport median CPU / CUDA {x:.4f} x | "
                + ("CUDA plus rapide" if x > 1 else "Aucun gain CUDA"),
                flush=True,
            )
        elif not ok:
            print("ECART de prix ou de reference. Aucun facteur valide.", flush=True)
        else:
            print("Un seul moteur mesure. Aucun facteur CPU / CUDA.", flush=True)
    write_json(root / "resultat.json", result)
    return ok
