"""Run from a source archive. Build locally even if a wheel already exists."""

from pathlib import Path
import argparse, os, platform, shutil, struct, subprocess, sys, tempfile, time, venv

ROOT = Path(__file__).resolve().parent


def step(i, label, cmd):
    print(f"\n[{i}/5] {label}", flush=True)
    subprocess.run([str(s) for s in cmd], cwd=ROOT, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--gpu-id", type=int, default=0)
    p.add_argument("--test", action="store_true")
    p.add_argument("--venv", type=Path, default=ROOT / ".venv")
    p.add_argument(
        "--locked", action="store_true", help="Use the CPython 3.12 reference versions"
    )
    a = p.parse_args()
    if sys.version_info < (3, 11) or struct.calcsize("P") != 8:
        raise SystemExit(
            "Use 64-bit Python 3.11 or newer. Recommended launcher: py -3.12"
        )
    if a.locked and sys.version_info[:2] != (3, 12):
        raise SystemExit("--locked requires CPython 3.12")
    if os.name == "nt" and platform.machine().lower() not in ("amd64", "x86_64"):
        raise SystemExit("Windows build targets x86-64")
    env = a.venv.resolve()
    py = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    started = time.monotonic()
    print(f"[1/5] Python {sys.version.split()[0]}, environnement {env}", flush=True)
    if not py.exists():
        venv.EnvBuilder(with_pip=True).create(env)
    if subprocess.check_output(
        [str(py), "-c", "import sys; print(sys.version_info[:2])"], text=True
    ).strip() != str(sys.version_info[:2]):
        raise SystemExit("Different Python in existing venv. Choose --venv .venv312")
    pip = [py, "-m", "pip", "--disable-pip-version-check"]
    with tempfile.TemporaryDirectory() as tmp:
        step(
            2,
            "Compilation C++17 et creation de la wheel",
            pip + ["wheel", "--no-deps", "--no-cache-dir", "-v", "-w", tmp, "."],
        )
        wheels = list(Path(tmp).glob("better_dupire-*.whl"))
        if len(wheels) != 1:
            raise RuntimeError("Expected one wheel")
        (ROOT / "dist").mkdir(exist_ok=True)
        wheel = ROOT / "dist" / wheels[0].name
        shutil.copy2(wheels[0], wheel)
    extras = ["bench"]
    if a.device == "cuda":
        extras.append("cuda")
    if a.test:
        extras.append("test")
    spec = "better-dupire[" + ",".join(extras) + "] @ " + wheel.as_uri()
    lock = ["-c", "constraints-py312.txt"] if a.locked else []
    if (
        subprocess.run(
            [*pip, "show", "better-dupire"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    ):
        # Reinstall this local wheel when rebuilding the same version.
        subprocess.check_call(
            [*pip, "install", "--no-deps", "--force-reinstall", str(wheel)]
        )
    step(3, "Installation pip", pip + ["install", *lock, spec])
    step(
        4,
        "Controle numerique natif",
        [
            py,
            "-m",
            "better_dupire",
            "doctor",
            "--device",
            a.device,
            "--gpu-id",
            a.gpu_id,
        ],
    )
    if a.test:
        step(5, "Tests de regression", [py, "-m", "pytest", "-q"])
    else:
        step(5, "Coherence des dependances", pip + ["check"])
    print(f"Wheel {wheel}\nTermine en {time.monotonic() - started:.1f} s", flush=True)


if __name__ == "__main__":
    main()
