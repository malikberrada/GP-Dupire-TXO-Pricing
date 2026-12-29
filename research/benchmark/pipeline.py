"""Paired wall times in fresh processes. No cached fit is consumed across trials."""

from pathlib import Path
import os
import subprocess
import sys
import time
from better_dupire.progress import write_json

HERE = Path(__file__).resolve().parent
PHASES = ("native", "courbes", "v2", "comparaison")
LABELS = (
    "Optimisation native 1.0.0",
    "Recalibration et verification des 1 319 courbes",
    "Etude V2 complete",
    "Regimes originaux, rejeu et statistiques",
)
VARS = (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def child(phase, dest, device, gpu_id, workers, quiet, study=None, legs=None):
    if phase == "v2":
        args = [str(HERE / "v2" / "run.py"), "study", "--source", str(dest.parent)]
    else:
        args = [str(HERE / "phase.py"), phase]
        if phase == "comparaison":
            args.extend(["--study", str(study if study else dest.parent / "v2")])
    if legs is not None:
        args.extend(["--legs", str(legs)])
    cmd = [
        sys.executable,
        "-u",
        *args,
        "--out",
        str(dest),
        "--device",
        device,
        "--gpu-id",
        str(gpu_id),
        "--workers",
        str(workers),
    ]
    if quiet:
        cmd.append("--quiet")
    env = {
        **os.environ,
        **{v: "1" for v in VARS},
        "PYTHONHASHSEED": "0",
        "PYTHONUNBUFFERED": "1",
        "PYTHONUTF8": "1",
    }
    t = time.perf_counter_ns()
    subprocess.run(cmd, env=env, check=True)
    return (time.perf_counter_ns() - t) / 1e9


def execute(folder, device, gpu_id, workers, quiet):
    folder.mkdir(parents=True, exist_ok=False)
    times = {}
    start = time.perf_counter_ns()
    for i, (phase, title) in enumerate(zip(PHASES, LABELS), 1):
        write_json(
            folder / "progression.json",
            dict(
                step=i,
                total=4,
                phase=phase,
                title=title,
                completed_s=times,
                started_unix=time.time(),
            ),
        )
        print(f"\n[{device.upper()} {i}/4] {title}", flush=True)
        times[phase] = child(phase, folder / phase, device, gpu_id, workers, quiet)
        print(
            f"[{device.upper()} {i}/4] {phase} termine en {times[phase]:.3f} s",
            flush=True,
        )
    elapsed = (time.perf_counter_ns() - start) / 1e9
    result = dict(
        device=device,
        gpu_id=gpu_id,
        workers=workers,
        wall_s=elapsed,
        through_v2_s=sum(times[k] for k in PHASES[:3]),
        stages_s=times,
    )
    write_json(folder / "horloge.json", result)
    write_json(
        folder / "progression.json",
        dict(phase="complete", step=4, total=4, completed_s=times),
    )
    return result
