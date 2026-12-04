"""Reproduce the whole experiment with one command: data cache -> experiment -> figures.

Usage:  python run_all.py [--config config.yaml] [--sealed]
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(*args: str) -> None:
    print(f"\n=== python {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--sealed", action="store_true")
    args = ap.parse_args()
    cfg = ["--config", args.config] if args.config else []
    if not (ROOT / "data" / "processed" / "ieee14_112.parquet").exists():
        run("prepare_data.py", *cfg)
    run("run_experiment.py", *cfg, *(["--sealed"] if args.sealed else []))
    run("make_figures.py", *cfg)


if __name__ == "__main__":
    main()
