"""Step 1: read the PSCAD archive, verify it, and cache data/processed/ieee14_112.parquet.

Usage:  python prepare_data.py [--config config.yaml]
"""
import argparse

from fdi.config import load_config
from fdi.data import prepare


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    prepare(load_config(args.config))


if __name__ == "__main__":
    main()
