"""Metrics. Everything is computed from the saved score tables, so figures and tables can be
rebuilt without retraining.

Row level   recall (falsified rows alarmed), FPR (alarms on the benign copy of every run),
            precision and F1 (all rows of all copies), ROC-AUC (threshold-free)
Event level detection rate (attack windows with >= 1 alarm) and detection delay (time from
            window start to first alarm)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def alarms(scores: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    return pd.DataFrame({d: scores[d].to_numpy() > thr for d, thr in thresholds.items()},
                        index=scores.index)


def summary(scores: pd.DataFrame, windows: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """One row per detector: recall, FPR, precision, F1, AUC, event detection, delay."""
    al = alarms(scores, thresholds)
    y = scores["label"].to_numpy().astype(bool)
    benign_copy = (scores["copy"] == 0).to_numpy()
    rows = []
    for d in thresholds:
        a = al[d].to_numpy()
        tp, fp = np.sum(a & y), np.sum(a & ~y)
        recall = tp / max(y.sum(), 1)
        precision = tp / max(tp + fp, 1)
        ev = event_table(scores, windows, al[d])
        rows.append({
            "detector": d,
            "recall": recall,
            "fpr": a[benign_copy].mean(),
            "precision": precision,
            "f1": 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall),
            "auc": roc_auc_score(y, scores[d].to_numpy()),
            "event_detection": ev["detected"].mean(),
            "median_delay_s": ev.loc[ev["detected"] & (ev["type"] != "replay"), "delay_s"].median(),
        })
    return pd.DataFrame(rows)


def event_table(scores: pd.DataFrame, windows: pd.DataFrame, alarm: pd.Series) -> pd.DataFrame:
    """Per attack window: detected? and delay of the first alarm (s)."""
    att = scores.loc[scores["window_id"] >= 0, ["window_id", "time_s"]].copy()
    att["alarm"] = alarm[att.index].to_numpy()
    first = att[att["alarm"]].groupby("window_id")["time_s"].min()
    ev = windows.set_index("window_id").copy()
    ev = ev[ev.index.isin(att["window_id"].unique())]
    ev["first_alarm_s"] = first.reindex(ev.index)
    ev["detected"] = ev["first_alarm_s"].notna()
    ev["delay_s"] = ev["first_alarm_s"] - ev["t_start"]
    return ev.reset_index()


def per_attack_recall(scores: pd.DataFrame, windows: pd.DataFrame, thresholds: dict,
                      by=("type", "direction", "size", "shape")) -> pd.DataFrame:
    """Row-level recall of each detector grouped by attack attributes (long format)."""
    al = alarms(scores, thresholds)
    att = scores["window_id"] >= 0
    frame = al[att].copy()
    frame["window_id"] = scores.loc[att, "window_id"].to_numpy()
    frame = frame.merge(windows, on="window_id", how="left")
    by = list(by)
    out = frame.groupby(by, dropna=False)[list(thresholds)].mean().reset_index()
    out["rows"] = frame.groupby(by, dropna=False).size().to_numpy()
    return out.melt(id_vars=by + ["rows"], var_name="detector", value_name="recall")


def fpr_by_scenario(scores: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    al = alarms(scores, thresholds)
    benign = scores["copy"] == 0
    frame = al[benign].copy()
    frame["scenario"] = scores.loc[benign, "scenario"].astype(str).to_numpy()
    out = frame.groupby("scenario")[list(thresholds)].mean().reset_index()
    return out.melt(id_vars="scenario", var_name="detector", value_name="fpr")


def fpr_by_profile(scores: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    al = alarms(scores, thresholds)
    benign = scores["copy"] == 0
    frame = al[benign].copy()
    for c in ("profile", "family"):
        frame[c] = scores.loc[benign, c].astype(str).to_numpy()
    out = frame.groupby(["family", "profile"])[list(thresholds)].mean().reset_index()
    return out.melt(id_vars=["family", "profile"], var_name="detector", value_name="fpr")


def physics_family_rates(scores: pd.DataFrame, windows: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Fraction of falsified rows on which each physics check family exceeds the threshold."""
    fam_cols = [c for c in scores.columns if c.startswith("phys_")]
    att = scores[scores["window_id"] >= 0]
    frame = (att[fam_cols] > threshold)
    frame["type"] = att["window_id"].map(windows.set_index("window_id")["type"]).to_numpy()
    out = frame.groupby("type")[fam_cols].mean().reset_index()
    out.columns = ["type"] + [c.removeprefix("phys_") for c in fam_cols]
    return out


def _tex_escape(text: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")):
        text = text.replace(a, b)
    return text


def to_latex(df: pd.DataFrame, path, caption: str, label: str, float_fmt="{:.3f}") -> None:
    r"""Write a booktabs LaTeX table (needs \usepackage{booktabs} in the report)."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "--" if np.isnan(v) else float_fmt.format(v)
        return _tex_escape(str(v))
    lines = [r"\begin{table}[t]", r"\centering\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{l" + "r" * (df.shape[1] - 1) + "}", r"\toprule",
             " & ".join(_tex_escape(str(c)) for c in df.columns) + r" \\", r"\midrule"]
    lines += [" & ".join(cell(v) for v in row) + r" \\" for row in df.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
