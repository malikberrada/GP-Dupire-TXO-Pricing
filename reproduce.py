"""Run, audit or monitor the TXO study. Use a separate destination for each run."""

from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference"
WINDOWS = REF / "windows"
SCRIPTS = ROOT / "research"
BENCH = SCRIPTS / "benchmark/bench_cli.py"
PAIRED = SCRIPTS / "paired/paired_cli.py"
AUDIT = SCRIPTS / "audit"
ENV = dict(
    os.environ,
    PYTHONHASHSEED="0",
    PYTHONUNBUFFERED="1",
    PYTHONUTF8="1",
    PYTHONDONTWRITEBYTECODE="1",
)
for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    ENV[key] = "1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def call(*args):
    subprocess.run(
        [sys.executable, "-u", *map(str, args)], env=ENV, cwd=ROOT, check=True
    )


def manifest_check(folder):
    seen = set()
    for line in (folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        h, name = line.split("  ", 1)
        file = (folder / name).resolve()
        if not file.is_relative_to(folder.resolve()) or name in seen or sha(file) != h:
            raise ValueError(f"Archive checksum mismatch for {name}")
        seen.add(name)
    if not seen:
        raise ValueError("Empty checksums")
    return len(seen)


def installed_sources():
    """Detect a stale package even when the version tag did not change."""
    import better_dupire

    source = ROOT / "src/better_dupire"
    installed = Path(better_dupire.__file__).resolve().parent
    files = [
        *source.rglob("*.py"),
        *source.glob("native/*.cu"),
        *source.glob("native/*.cpp"),
        source / "data/manifest.json",
    ]
    for path in files:
        dest = installed / path.relative_to(source)
        if not dest.is_file() or sha(dest) != sha(path):
            raise ValueError(
                f"Installed copy differs for {path.name}. Rebuild the wheel."
            )


def provenance(args):
    from importlib.metadata import version

    paths = [
        ROOT / "reproduce.py",
        *sorted(SCRIPTS.rglob("*.py")),
        *sorted((ROOT / "src/better_dupire").rglob("*.py")),
    ]
    for suffix in ("*.cu", "*.cpp"):
        paths.extend(sorted((ROOT / "src/better_dupire/native").glob(suffix)))
    code = hashlib.sha256("".join(sha(f) for f in paths).encode()).hexdigest()
    return dict(
        command=args.command,
        device=args.device,
        gpu_id=args.gpu_id,
        workers=args.workers,
        python=sys.version,
        versions={
            k: version(k)
            for k in (
                "numpy",
                "scipy",
                "pandas",
                "quadprog",
                "QuantLib",
                "better-dupire",
            )
        },
        code=code,
        data=sha(ROOT / "src/better_dupire/data/manifest.json"),
        reference=sha(REF / "SHA256SUMS"),
    )


def seal(folder):
    return {
        p.relative_to(folder).as_posix(): sha(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and "cache" not in p.relative_to(folder).parts
    }


def inspect(out):
    state = load(out / "progress.json")
    summary = {k: v for k, v in state.items() if k not in ("seals", "config")}
    if state["status"] == "running":
        label = state.get("phase")
        if label == "bench":
            f = out / "bench/status.json"
            if f.is_file():
                row = load(f)
                summary["pass"] = row.get("folder")
                d = out / "bench" / row.get("folder", "")
                if (d / "progression.json").is_file():
                    info = load(d / "progression.json")
                    summary["stage"] = info.get("title", info["phase"])
                    step = d / info["phase"] / "status.json"
                    if step.is_file():
                        summary["detail"] = load(step)
        elif label == "paired" and (out / "paired/status.json").is_file():
            summary["detail"] = load(out / "paired/status.json")
        elif label == "comparators" and (out / "comparators/selection.json").is_file():
            summary["detail"] = "Fitting held-out dates"
    return summary


def verify_snapshot(out):
    print("[1/4] Frozen inputs, observation masks and native CPU engine", flush=True)
    print(manifest_check(REF), "reference files verified")
    call("-m", "better_dupire", "doctor", "--device", "cpu")
    print(
        "[2/4] Independent prices, quote provenance, scores and intervals", flush=True
    )
    call(
        PAIRED,
        "verify",
        "--quick",
        "--source",
        WINDOWS / "01cu-1",
        "--out",
        WINDOWS / "paired",
    )
    print("[3/4] Monthly errors, calendar checks and comparator intervals", flush=True)
    call(
        AUDIT / "controle.py",
        WINDOWS / "paired",
        "--jcf1",
        REF / "comparators",
        "--out",
        out,
    )
    print("[4/4] Calendar check with decimal arithmetic", flush=True)
    call(AUDIT / "precision.py", WINDOWS / "paired", out)
    print(
        "PASS | archived observations and scores checked. No model refit.", flush=True
    )


def run(a):
    out = a.out.resolve()
    if (
        out == ROOT
        or out.is_relative_to(REF)
        or out.is_relative_to(SCRIPTS)
        or out.is_relative_to(ROOT / "src")
    ):
        raise ValueError("Use a fresh output directory outside source and references")
    if a.command == "paired":
        manifest_check(REF)
    spec = provenance(a)
    progress = out / "progress.json"
    if out.exists() and any(out.iterdir()):
        if not a.resume or not progress.is_file():
            raise FileExistsError("Choose a new --out or use --resume for the same run")
        state = load(progress)
        if state["config"] != spec:
            raise ValueError("Code, versions or parameters changed. Use a new --out.")
        if state["status"] == "complete":
            expected = {"paired", "audit"}
            if a.command == "full":
                expected.update(["bench", "comparators"])
            if set(state["seals"]) == expected and all(
                seal(out / name) == h for name, h in state["seals"].items()
            ):
                print("Already complete. Verified stage hashes at", out)
                return
            raise ValueError("A completed output changed")
    else:
        out.mkdir(parents=True, exist_ok=True)
        state = dict(
            config=spec, seals={}, started=datetime.now(timezone.utc).isoformat()
        )
    full = a.command == "full"
    source = out / "bench" if full else WINDOWS / "01cu-1"
    comp = out / "comparators" if full else REF / "comparators"
    paired = out / "paired"
    gpu = ["--gpu-id", a.gpu_id, "--workers", a.workers]
    steps = ["bench", "paired", "comparators", "audit"] if full else ["paired", "audit"]
    state["total"] = len(steps)
    try:
        for i, name in enumerate(steps, 1):
            state.update(step=i, status="running", phase=name, error=None)
            save(progress, state)
            dest = out / name
            print(f"\n[{i}/{len(steps)}] {name}", flush=True)
            if name in state["seals"]:
                if seal(dest) != state["seals"][name]:
                    raise ValueError("Completed stage changed " + name)
                print("Verified existing stage", name)
                continue
            if name == "bench":
                if (dest / "status.json").exists() and load(dest / "status.json")[
                    "state"
                ] == "complete":
                    call(BENCH, "verify", "--out", dest)
                else:
                    resume = ["--resume"] if (dest / "session.json").exists() else []
                    call(
                        BENCH,
                        "bench",
                        "--devices",
                        a.device,
                        *gpu,
                        "--repeat",
                        1,
                        "--out",
                        dest,
                        *resume,
                    )
            elif name == "paired":
                resume = ["--resume"] if (dest / "session.json").exists() else []
                call(
                    PAIRED,
                    "study",
                    "--source",
                    source,
                    "--device",
                    a.device,
                    *gpu,
                    "--scale",
                    4,
                    "--out",
                    dest,
                    *resume,
                )
            else:
                # Preserve partial results. These short steps can restart cleanly.
                if dest.exists():
                    dest.rename(dest.with_name(f"{name}.unfinished-{time.time_ns()}"))
                if name == "comparators":
                    call(
                        SCRIPTS / "comparators/fit.py",
                        "--workers",
                        a.workers,
                        "--out",
                        dest,
                    )
                else:
                    manifest_check(REF)
                    call(AUDIT / "controle.py", paired, "--jcf1", comp, "--out", dest)
                    call(AUDIT / "precision.py", paired, dest)
                    fresh = ["--comparators", comp] if full else []
                    call(
                        AUDIT / "compare.py", "--paired", paired, "--out", dest, *fresh
                    )
            state["seals"][name] = seal(dest)
            save(progress, state)
        state.update(status="complete", finished=datetime.now(timezone.utc).isoformat())
        save(progress, state)
    except BaseException as exc:
        state.update(
            status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            error=str(exc)[:800],
        )
        save(progress, state)
        raise
    print("Results", out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options = p.add_subparsers(dest="command", required=True)
    v = options.add_parser(
        "verify", help="Audit bundled reference prices without fitting"
    )
    v.add_argument("--out", type=Path, help="Optional new directory for audit tables")
    for label, msg in [
        (
            "paired",
            "Refit both models on common pairs from the checked-in V2 selection",
        ),
        ("full", "Refit native models, V2, regimes, eSSVI and SANOS from quotes"),
    ]:
        q = options.add_parser(label, help=msg)
        q.add_argument("--out", type=Path, default=ROOT / "runs" / label)
        q.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        q.add_argument("--gpu-id", type=int, default=0)
        q.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
        q.add_argument("--resume", action="store_true")
    s = options.add_parser("status", help="Read a paired or full run")
    s.add_argument("--out", type=Path, default=ROOT / "runs/full")
    s.add_argument("--watch", action="store_true")
    a = p.parse_args()
    if a.command != "status":
        installed_sources()
    if a.command == "status" and not (a.out / "progress.json").is_file():
        p.error("No progress.json yet. Check --out and the first startup messages.")
    if a.command == "status":
        while True:
            info = inspect(a.out.resolve())
            print(json.dumps(info, ensure_ascii=False), flush=True)
            if not a.watch or info["status"] != "running":
                break
            time.sleep(3)
    elif a.command == "verify":
        if a.out:
            if a.out.exists():
                p.error("--out must be a new folder")
            verify_snapshot(a.out.resolve())
        else:
            with tempfile.TemporaryDirectory() as tmp:
                verify_snapshot(Path(tmp) / "audit")
    else:
        if not 1 <= a.workers <= 61 or a.gpu_id < 0:
            p.error("Expected 1-61 workers and a nonnegative GPU index")
        run(a)


if __name__ == "__main__":
    main()
