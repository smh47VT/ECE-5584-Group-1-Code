"""Physics consistency checks for the IEEE 14-bus measurements.

Every check is a residual in MW that is ~0 for physically consistent data:

kcl_bXX      Kirchhoff's current law at bus XX: sum of measured outgoing P flows minus the
             metered injection (PG1, PG2, PSC3/6/8, -P9). Buses whose load is not metered
             use a constant pseudo-load fitted on benign fit data (in this dataset only the
             bus-9 data-center load changes; all other loads are constant).
identity_b9  bus-9 meter identity P9 = c * sqrt(3) * V9 * I9 (Q9 = 0 in this dataset).
end_i_j      branch-end identity |S_ij| = k_ij * V_ij * I_ij from the raw V/I channels.
loss_i_j     line-loss consistency P_ij + P_ji = a_ij * I_ij^2 + b_ij.

Constants (pseudo-loads, c, k, a, b) and a robust scale per check are fitted on benign
rows of the fit split only. The normalised residual |r - median| / scale is ~1 at the
99.9th percentile of benign fit data; the physics score is the maximum over all checks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FAMILIES = ["kcl", "identity", "end", "loss"]

# Metered injection at a bus, in MW, as (channel, factor): injection = factor * channel.
INJECTION_METERS = {
    1: ("PG1", 100.0),
    2: ("PG2", 100.0),
    3: ("PSC3", 100.0),
    6: ("PSC6", 100.0),
    8: ("PSC8", 100.0),
    9: ("P9_MW", -1.0),   # a load: injection is minus the consumed power
}


@dataclass
class Topology:
    """Network structure recovered from the measurement column names."""
    p_ends: list[tuple[int, int]]                 # (i, j) with P_i_j and Q_i_j
    vi_ends: list[tuple[int, int]]                # (i, j) with V_i_j_RAW and I_i_j_RAW
    lines: list[tuple[int, int]]                  # undirected branches (i < j)
    buses: list[int]
    out_flows: dict[int, list[str]] = field(default_factory=dict)

    @classmethod
    def from_columns(cls, columns) -> "Topology":
        p_ends = sorted({tuple(map(int, m.groups())) for c in columns
                         if (m := re.fullmatch(r"P(\d+)_(\d+)_PU", c))})
        vi_ends = sorted({tuple(map(int, m.groups())) for c in columns
                          if (m := re.fullmatch(r"V(\d+)_(\d+)_RAW", c))})
        lines = sorted({tuple(sorted(e)) for e in p_ends})
        buses = sorted({b for e in p_ends for b in e})
        out = {b: [f"P{i}_{j}_PU" for i, j in p_ends if i == b] for b in buses}
        return cls(p_ends, vi_ends, lines, buses, out)

    def current_channel(self, i: int, j: int) -> str | None:
        """Raw current channel measured at either end of line i-j."""
        for a, b in ((i, j), (j, i)):
            if (a, b) in self.vi_ends:
                return f"I{a}_{b}_RAW"
        return None


def raw_residuals(df: pd.DataFrame, topo: Topology, params: dict | None = None) -> pd.DataFrame:
    """Unnormalised residuals (MW). With params=None, returns the quantities needed to fit."""
    out = {}
    for b in topo.buses:
        flow = 100.0 * df[topo.out_flows[b]].to_numpy().sum(axis=1)
        inj = 0.0
        if b in INJECTION_METERS:
            ch, fac = INJECTION_METERS[b]
            inj = fac * df[ch].to_numpy()
        out[f"kcl_b{b:02d}"] = flow - inj        # = pseudo-load (constant) where unmetered
    s_meter = np.sqrt(3.0) * df["V9_RMS"].to_numpy() * df["I9_RMS"].to_numpy()
    c = 1.0 if params is None else params["identity_c"]
    out["identity_b9"] = df["P9_MW"].to_numpy() - c * s_meter
    for i, j in topo.vi_ends:
        s = 100.0 * np.hypot(df[f"P{i}_{j}_PU"].to_numpy(), df[f"Q{i}_{j}_PU"].to_numpy())
        vi = df[f"V{i}_{j}_RAW"].to_numpy() * df[f"I{i}_{j}_RAW"].to_numpy()
        k = 1.0 if params is None else params["end_k"][f"{i}_{j}"]
        out[f"end_{i}_{j}"] = s - k * vi
    for i, j in topo.lines:
        ich = topo.current_channel(i, j)
        if ich is None:
            continue
        loss = 100.0 * (df[f"P{i}_{j}_PU"].to_numpy() + df[f"P{j}_{i}_PU"].to_numpy())
        a, b = (0.0, 0.0) if params is None else params["loss_ab"][f"{i}_{j}"]
        out[f"loss_{i}_{j}"] = loss - (a * df[ich].to_numpy() ** 2 + b)
    return pd.DataFrame(out, index=df.index)


class PhysicsChecks:
    """Fit the check constants on benign data and score new data."""

    def __init__(self, scale_floor_mw: float = 1e-3, quantile: float = 0.999):
        self.scale_floor = scale_floor_mw
        self.quantile = quantile
        self.topo: Topology | None = None
        self.params: dict = {}
        self.center: pd.Series | None = None
        self.scale: pd.Series | None = None

    def fit(self, benign: pd.DataFrame) -> "PhysicsChecks":
        self.topo = Topology.from_columns(benign.columns)
        s_meter = np.sqrt(3.0) * benign["V9_RMS"] * benign["I9_RMS"]
        params = {"identity_c": float(np.median(benign["P9_MW"] / s_meter)), "end_k": {}, "loss_ab": {}}
        for i, j in self.topo.vi_ends:
            s = 100.0 * np.hypot(benign[f"P{i}_{j}_PU"], benign[f"Q{i}_{j}_PU"])
            vi = benign[f"V{i}_{j}_RAW"] * benign[f"I{i}_{j}_RAW"]
            params["end_k"][f"{i}_{j}"] = float(np.median(s / vi))
        for i, j in self.topo.lines:
            ich = self.topo.current_channel(i, j)
            if ich is None:
                continue
            loss = 100.0 * (benign[f"P{i}_{j}_PU"] + benign[f"P{j}_{i}_PU"]).to_numpy()
            design = np.column_stack([benign[ich].to_numpy() ** 2, np.ones(len(benign))])
            coef, *_ = np.linalg.lstsq(design, loss, rcond=None)
            params["loss_ab"][f"{i}_{j}"] = (float(coef[0]), float(coef[1]))
        self.params = params
        r = raw_residuals(benign, self.topo, params)
        self.center = r.median()                       # includes the bus pseudo-loads
        dev = (r - self.center).abs()
        self.scale = dev.quantile(self.quantile).clip(lower=self.scale_floor)
        return self

    def normalized(self, df: pd.DataFrame) -> pd.DataFrame:
        """|residual - center| / scale for every check (one column per check)."""
        r = raw_residuals(df, self.topo, self.params)
        return (r - self.center).abs() / self.scale

    def family_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        z = self.normalized(df)
        return pd.DataFrame({f: z[[c for c in z.columns if c.startswith(f)]].max(axis=1)
                             for f in FAMILIES}, index=df.index)

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return self.normalized(df).max(axis=1).to_numpy()

    def summary(self) -> pd.DataFrame:
        """Table of every check with its fitted center and scale (for the report/appendix)."""
        return pd.DataFrame({"center_mw": self.center, "scale_mw": self.scale})
