"""Step 3: draw every report figure from the saved results (no retraining).

Usage:  python make_figures.py [--config config.yaml]
Output: results/figures/figNN_*.pdf (vector, for LaTeX) and .png
"""
import argparse

from fdi.config import load_config
from fdi.figures import make_all


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    make_all(load_config(args.config))


if __name__ == "__main__":
    main()
