"""Configuration loading and global reproducibility settings."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None) -> dict:
    """Read config.yaml and turn the entries of `paths` into absolute Paths."""
    path = Path(path) if path else REPO_ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for key, value in cfg["paths"].items():
        p = Path(value)
        cfg["paths"][key] = p if p.is_absolute() else REPO_ROOT / p
    return cfg


def set_seed(seed: int) -> None:
    """Seed every random generator the experiment touches."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def results_dir(cfg: dict, *parts: str) -> Path:
    """Return (and create) a folder under the results directory."""
    p = cfg["paths"]["results"].joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
