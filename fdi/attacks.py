"""False data injection (FDI) attacks reproduced on the benign PSCAD runs.

An FDI attack changes *reported* measurements only; the physical grid is untouched. We
therefore create an attacked copy of a benign run by editing measurement columns inside
attack windows and labelling those rows.

Attack magnitude. Every injection attack pretends that the bus-9 data-center load differs
from the truth by dP9(t) = sign * size * g(t) * P9_true(t) MW, where sign = +1 for
over-reporting and -1 for under-reporting, size is a fraction (1 % ... 50 %) and g(t) is the
temporal shape (step, ramp, pulse). The attack types differ in which channels the attacker
controls and therefore how consistent the falsified data are with the grid physics:

meter_p9          only the reported data-center power P9 (naive single-meter attack)
meter_full        the whole bus-9 meter (P9, I9, V9), so P9 = sqrt(3) V9 I9 still holds
bus9_local        the bus-9 meter + the bus-9 end of every incident line (P, Q, V, I):
                  KCL at bus 9 still holds; only the far line ends betray the attack
line_flow         a single line meter (bus-9 end of line 9-4) reports the extra power
network_stealthy  every measurement channel moves by the first-order sensitivity of the
                  grid to a real bus-9 load change (a = H c): linear physics is satisfied
replay            all channels replaced by a segment recorded earlier in the same run

The sensitivity vector h (d channel / d P9) is estimated by ordinary least squares on clean
benign fit runs, so an attack built from it is what a well-informed attacker with access
to historical data could construct. OLS preserves every exact linear identity in the data,
so KCL holds exactly under network_stealthy and bus9_local injections.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

INJECTION_TYPES = ["meter_p9", "meter_full", "bus9_local", "line_flow", "network_stealthy"]
LINE_FLOW_CHANNEL = "P9_4_PU"


@dataclass(frozen=True)
class AttackSpec:
    type: str
    direction: str      # over / under / none (replay)
    size: float         # fraction of the true bus-9 load (nan for replay)
    shape: str          # step / ramp / pulse / replay

    @property
    def name(self) -> str:
        if self.type == "replay":
            return "replay"
        return f"{self.type}|{self.direction}|{self.size:g}|{self.shape}"


def catalogue(cfg: dict, training: bool = False) -> list[AttackSpec]:
    """All attack specs (evaluation) or the 'common' specs the supervised models train on."""
    a = cfg["attacks"]
    src = a["train"] if training else a
    specs = [AttackSpec(t, d, float(s), sh)
             for t in src["types"] if t != "replay"
             for d in src["directions"] for s in src["sizes"] for sh in src["shapes"]]
    if "replay" in src["types"]:
        specs.append(AttackSpec("replay", "none", math.nan, "replay"))
    return specs


def is_seen(spec: AttackSpec, cfg: dict) -> bool:
    """Was this kind of attack in the supervised training catalogue?"""
    tr = cfg["attacks"]["train"]
    return (spec.type in tr["types"] and spec.shape in tr["shapes"]
            and spec.direction in tr["directions"]
            and any(math.isclose(spec.size, s) for s in tr["sizes"]))


def channel_set(attack_type: str, meas_cols: list[str]) -> list[str]:
    """Measurement channels the attacker controls for each injection type."""
    if attack_type == "meter_p9":
        return ["P9_MW"]
    if attack_type == "meter_full":
        return ["P9_MW", "I9_RMS", "V9_RMS"]
    if attack_type == "bus9_local":
        local = [c for c in meas_cols
                 if c.startswith(("P9_", "Q9_", "V9_", "I9_")) and c not in ("P9_MW",)]
        return ["P9_MW", "BUS09_V_POS_PU"] + local
    if attack_type == "line_flow":
        return [LINE_FLOW_CHANNEL]
    if attack_type == "network_stealthy":
        return list(meas_cols)
    raise ValueError(attack_type)


def fit_sensitivity(clean_runs: pd.DataFrame, meas_cols: list[str]) -> pd.Series:
    """h_c = d channel_c / d P9 from pooled within-run OLS on clean benign runs."""
    x = clean_runs["P9_MW"] - clean_runs.groupby("case_id", observed=True)["P9_MW"].transform("mean")
    z = clean_runs[meas_cols] - clean_runs.groupby("case_id", observed=True)[meas_cols].transform("mean")
    h = (z.mul(x, axis=0).sum() / float((x ** 2).sum()))
    h["P9_MW"] = 1.0
    return h


def shape_profile(shape: str, n: int, dt: float, pulse_period_s: float) -> np.ndarray:
    """g(t) in [0, 1] over an attack window of n samples."""
    t = np.arange(n) * dt
    if shape == "step":
        return np.ones(n)
    if shape == "ramp":
        return (np.arange(n) + 1) / n
    if shape == "pulse":
        return ((t % pulse_period_s) < pulse_period_s / 2).astype(float)
    raise ValueError(shape)


def plan_windows(time_s: np.ndarray, cfg: dict, rng: np.random.Generator) -> list[tuple[int, int]]:
    """Non-overlapping attack windows [start, stop) as row indices of one run."""
    a = cfg["attacks"]
    dt = float(np.median(np.diff(time_s)))
    n_win = int(round(a["window_s"] / dt))
    windows, t = [], a["first_start_s"]
    while True:
        t += rng.uniform(0.0, a["jitter_s"])
        start = int(np.searchsorted(time_s, t - 1e-9))
        stop = start + n_win
        if stop > len(time_s):
            break
        windows.append((start, stop))
        t = time_s[stop - 1] + dt + a["gap_s"]
    return windows


def inject(run: pd.DataFrame, true_run: pd.DataFrame, spec: AttackSpec, start: int, stop: int,
           h: pd.Series, meas_cols: list[str], cfg: dict, rng: np.random.Generator) -> np.ndarray:
    """Falsify rows [start, stop) of `run` in place. Returns the per-row 'is falsified' mask."""
    n = stop - start
    rows = run.index[start:stop]
    if spec.type == "replay":
        dt = float(np.median(np.diff(true_run["time_s"].to_numpy())))
        lag = int(round(rng.uniform(*cfg["attacks"]["replay_lag_s"]) / dt))
        src = start - lag if start - lag >= 0 else start + lag
        src = int(np.clip(src, 0, len(true_run) - n))
        run.loc[rows, meas_cols] = true_run[meas_cols].iloc[src:src + n].to_numpy()
        return np.ones(n, dtype=bool)

    dt = float(np.median(np.diff(true_run["time_s"].to_numpy())))
    g = shape_profile(spec.shape, n, dt, cfg["attacks"]["pulse_period_s"])
    sign = 1.0 if spec.direction == "over" else -1.0
    d_p9 = sign * spec.size * g * true_run["P9_MW"].iloc[start:stop].to_numpy()   # MW
    if spec.type == "line_flow":
        # the falsely claimed extra load arrives over line 9-4 (flow out of bus 9 drops)
        run.loc[rows, LINE_FLOW_CHANNEL] = run.loc[rows, LINE_FLOW_CHANNEL].to_numpy() - d_p9 / 100.0
    else:
        cols = channel_set(spec.type, meas_cols)
        delta = np.outer(d_p9, h[cols].to_numpy())
        run.loc[rows, cols] = run.loc[rows, cols].to_numpy() + delta
    return g > 0


def deal_specs(specs: list[AttackSpec], n_needed: int, rng: np.random.Generator) -> list[AttackSpec]:
    """Balanced assignment: shuffled full passes over the catalogue."""
    out = []
    while len(out) < n_needed:
        order = rng.permutation(len(specs))
        out.extend(specs[i] for i in order)
    return out[:n_needed]


def attack_split(runs: pd.DataFrame, specs: list[AttackSpec], copies: int, h: pd.Series,
                 meas_cols: list[str], cfg: dict, seed: int):
    """Create attacked copies of every run in `runs`.

    Returns
    -------
    frames  : list of DataFrames (benign copy 0 + attacked copies 1..copies of every run), each
              with columns `copy`, `label` (row falsified) and `window_id` (-1 if benign)
    windows : DataFrame with one row per attack window (spec, run, copy, start/stop time, seen)
    """
    rng = np.random.default_rng(seed)
    case_ids = sorted(runs["case_id"].unique())
    plans = {}
    for cid in case_ids:
        t = runs.loc[runs["case_id"] == cid, "time_s"].to_numpy()
        plans[cid] = [plan_windows(t, cfg, rng) for _ in range(copies)]
    n_total = sum(len(w) for p in plans.values() for w in p)
    dealt = iter(deal_specs(specs, n_total, rng))

    frames, wins, wid = [], [], 0
    for cid in case_ids:
        true_run = runs[runs["case_id"] == cid].reset_index(drop=True)
        benign = true_run.copy()
        benign["copy"], benign["label"], benign["window_id"] = 0, 0, -1
        frames.append(benign)
        for c, plan in enumerate(plans[cid], start=1):
            run = true_run.copy()
            label = np.zeros(len(run), dtype=np.int8)
            window_id = np.full(len(run), -1, dtype=np.int32)
            for start, stop in plan:
                spec = next(dealt)
                mask = inject(run, true_run, spec, start, stop, h, meas_cols, cfg, rng)
                label[start:stop] = mask
                window_id[start:stop] = np.where(mask, wid, -1)
                wins.append({"window_id": wid, "case_id": cid, "copy": c, "attack": spec.name,
                             "type": spec.type, "direction": spec.direction, "size": spec.size,
                             "shape": spec.shape, "t_start": true_run["time_s"].iat[start],
                             "t_stop": true_run["time_s"].iat[stop - 1],
                             "seen": is_seen(spec, cfg)})
                wid += 1
            run["copy"], run["label"], run["window_id"] = c, label, window_id
            frames.append(run)
    windows = pd.DataFrame(wins)
    return frames, windows
