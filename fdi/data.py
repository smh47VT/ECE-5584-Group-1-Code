"""Read the IEEE14_112 PSCAD archive, verify it and cache it as one parquet table.

One row = one 10 ms snapshot of one run. Metadata columns (profile, scenario, split, ...)
are kept apart from the measurement channels that detectors are allowed to see.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

SCENARIO_TAGS = {
    "clean": "CLN",
    "load_step_plus10": "P10",
    "load_step_minus15": "M15",
    "load_ramp_plus10": "R10",
}
SCENARIO_ORDER = list(SCENARIO_TAGS)
SPLIT_ORDER = ["fit", "calibration", "test_familiar", "test_unseen", "sealed"]

# Channels taken from the FullRaw file, renamed to short names.
# P9_MW is the reported bus-9 data-center load in MW (benign runs: reported == true).
FULLRAW_CHANNELS = {
    "P9_REPORTED__Main": "P9_MW",
    "I9_RMS_TRUE": "I9_RMS",
    "V9_RMS_TRUE": "V9_RMS",
    "PG1_TRUE": "PG1",
    "PG2_TRUE": "PG2",
    "PSC3_TRUE": "PSC3",
    "PSC6_TRUE": "PSC6",
    "PSC8_TRUE": "PSC8",
}
# Read only to verify the archive or describe the workload; never given to detectors.
FULLRAW_META = {
    "DC_SCALE": "DC_SCALE",
    "ATTACK_LABEL__Main": "ATTACK_LABEL",
    "FDI_GAIN__Main": "FDI_GAIN",
    "P9_4_TRUE": "P9_4_TRUE",
}
META_COLUMNS = ["case_id", "profile", "scenario", "split", "family", "batch", "time_s", "DC_SCALE"]

_ORGANIZED_PATTERN = re.compile(r"BUS\d+_V_POS_PU|[PQ]\d+_\d+_PU|[VI]\d+_\d+_RAW")


def is_measurement(col: str) -> bool:
    """True for channels a grid operator would receive (and an attacker could falsify)."""
    return bool(_ORGANIZED_PATTERN.fullmatch(col)) or col in FULLRAW_CHANNELS.values()


def measurement_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if is_measurement(c)]


def family_of(profile: str, cfg: dict) -> str:
    for family, profiles in cfg["data"]["families"].items():
        if profile in profiles:
            return family
    raise KeyError(f"profile {profile} has no family in config.yaml")


def read_manifest(cfg: dict) -> pd.DataFrame:
    root = cfg["paths"]["dataset_root"]
    man = pd.read_csv(root / "manifest" / "ieee14_112_packaging_manifest.csv", encoding="utf-8-sig")
    man = man.rename(columns={"profile_id": "profile"})
    man["family"] = [family_of(p, cfg) for p in man["profile"]]
    sealed = set(cfg["data"]["sealed_profiles"])
    man.loc[man["profile"].isin(sealed), "split"] = "sealed"
    return man


def _run_files(root: Path, profile: str, scenario: str) -> tuple[Path, Path]:
    tag = SCENARIO_TAGS[scenario]
    folder = root / "runs" / f"{profile}__{scenario}" / "organized_csv"
    return (folder / f"{profile}_{tag}_All14Buses_20Branches.csv",
            folder / f"{profile}_{tag}_FullRaw_AllChannels.csv")


def load_run(root: Path, profile: str, scenario: str) -> pd.DataFrame:
    """Load one run: organized measurement channels + selected FullRaw channels."""
    org_path, raw_path = _run_files(root, profile, scenario)
    org = pd.read_csv(org_path, engine="pyarrow")
    keep = ["time_s"] + [c for c in org.columns if _ORGANIZED_PATTERN.fullmatch(c)]
    org = org[keep]
    wanted = {**FULLRAW_CHANNELS, **FULLRAW_META}
    raw = pd.read_csv(raw_path, engine="pyarrow", usecols=list(wanted))
    raw = raw.rename(columns=wanted)
    if len(raw) != len(org):
        raise ValueError(f"{profile}/{scenario}: organized and FullRaw lengths differ")
    return pd.concat([org, raw], axis=1)


def prepare(cfg: dict, verbose: bool = True) -> pd.DataFrame:
    """Load all runs, run integrity checks, write parquet + a JSON check report."""
    root = cfg["paths"]["dataset_root"]
    if not (root / "manifest").exists():
        raise FileNotFoundError(
            f"Dataset not found at {root}. Extract IEEE14_112_dataset.zip there (README, section Data).")
    man = read_manifest(cfg)
    dcfg = cfg["data"]
    frames, problems = [], []
    for k, row in enumerate(man.itertuples(index=False), 1):
        run = load_run(root, row.profile, row.scenario)
        n = len(run)
        dt = np.diff(run["time_s"].to_numpy())
        if n != dcfg["expected_rows_per_run"]:
            problems.append(f"{row.case_id}: {n} rows")
        if not np.allclose(dt, dcfg["sample_period_s"], atol=1e-6):
            problems.append(f"{row.case_id}: irregular time step")
        if run.isna().any().any():
            problems.append(f"{row.case_id}: NaN values")
        if (run["ATTACK_LABEL"] != 0).any() or (run["FDI_GAIN"] != 1).any():
            problems.append(f"{row.case_id}: archive contains an attack label or FDI gain != 1")
        if not np.allclose(run["P9_4_TRUE"], run["P9_4_PU"], atol=1e-12):
            problems.append(f"{row.case_id}: P9_4_PU differs from P9_4_TRUE")
        run = run.drop(columns=["ATTACK_LABEL", "FDI_GAIN", "P9_4_TRUE"])
        for col in ["case_id", "profile", "scenario", "split", "family", "batch"]:
            run.insert(0, col, getattr(row, col))
        frames.append(run)
        if verbose and k % 16 == 0:
            print(f"  loaded {k}/{len(man)} runs")
    df = pd.concat(frames, ignore_index=True)
    for col in ["case_id", "profile", "scenario", "split", "family", "batch"]:
        df[col] = df[col].astype("category")

    n_runs = df["case_id"].nunique()
    if n_runs != dcfg["expected_runs"]:
        problems.append(f"expected {dcfg['expected_runs']} runs, found {n_runs}")
    meas = measurement_columns(df)
    report = {
        "runs": int(n_runs),
        "rows": int(len(df)),
        "measurement_channels": len(meas),
        "channel_groups": {
            "bus_voltage_magnitude": sum(c.startswith("BUS") for c in meas),
            "branch_P": sum(bool(re.fullmatch(r"P\d+_\d+_PU", c)) for c in meas),
            "branch_Q": sum(bool(re.fullmatch(r"Q\d+_\d+_PU", c)) for c in meas),
            "branch_V_raw": sum(bool(re.fullmatch(r"V\d+_\d+_RAW", c)) for c in meas),
            "branch_I_raw": sum(bool(re.fullmatch(r"I\d+_\d+_RAW", c)) for c in meas),
            "bus9_meter_and_generators": len(FULLRAW_CHANNELS),
        },
        "runs_per_split": df.groupby("split", observed=True)["case_id"].nunique().to_dict(),
        "problems": problems,
    }
    out = cfg["paths"]["processed"]
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "ieee14_112.parquet", index=False)
    with open(out / "data_checks.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    if verbose:
        print(json.dumps(report, indent=2))
    if problems:
        raise ValueError(f"dataset checks failed: {problems[:5]}")
    return df


def load_processed(cfg: dict, drop_startup: bool = True) -> pd.DataFrame:
    """Read the cached table (building it first if needed)."""
    path = cfg["paths"]["processed"] / "ieee14_112.parquet"
    df = pd.read_parquet(path) if path.exists() else prepare(cfg)
    if drop_startup:
        df = df[df["time_s"] >= cfg["data"]["startup_cutoff_s"] - 1e-9].reset_index(drop=True)
    return df


def iter_runs(df: pd.DataFrame):
    """Yield (case_id, run DataFrame) in a fixed order."""
    for case_id in sorted(df["case_id"].unique()):
        yield case_id, df[df["case_id"] == case_id].reset_index(drop=True)
