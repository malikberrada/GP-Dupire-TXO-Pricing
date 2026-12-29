"""Entrée d'un processus neuf. Aucun prix antérieur au passage en cours."""

import argparse
from pathlib import Path
import sys
import os

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "v2"))
sys.path.insert(0, str(HERE / "v2" / "core"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["native", "courbes", "comparaison"])
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--gpu-id", type=int, required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--study", type=Path)
    p.add_argument("--legs", type=Path)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()
    from common import dump
    from timing import Counter
    from threadpoolctl import threadpool_limits
    import better_dupire as bd

    if bd.__version__ != "1.0.0":
        raise RuntimeError("Installer better-dupire 1.0.0")
    dest = args.out
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"Sortie non vide {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    counter = Counter()
    with threadpool_limits(limits=1):
        counter.start()
        try:
            if args.phase == "native":
                from better_dupire.cli import main as native

                native(
                    [
                        "run",
                        "--mode",
                        "full",
                        "--device",
                        args.device,
                        "--gpu-id",
                        str(args.gpu_id),
                        "--workers",
                        str(args.workers),
                        "--bootstrap",
                        "3000",
                        "--seed",
                        "7761918",
                        "--block",
                        "20",
                        "--nodes",
                        "1001",
                        "--steps-per-day",
                        "16",
                        "--out",
                        str(dest),
                    ]
                    + (["--no-progress"] if args.quiet else [])
                )
            elif args.phase == "courbes":
                from exporter import export

                rep = export(
                    dest.parent / "native",
                    dest,
                    args.gpu_id,
                    args.workers,
                    not args.quiet,
                    args.device,
                )
                if rep["repricing"] != "PASS":
                    raise RuntimeError("Prix exportes differents du calcul natif")
            else:
                from match import run

                run(args)
        finally:
            counter.save(dest / "calls.json")
    dump(
        dest / "process.json",
        dict(
            phase=args.phase, device=args.device, pid=os.getpid(), workers=args.workers
        ),
    )


if __name__ == "__main__":
    main()
