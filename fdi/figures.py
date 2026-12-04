"""Report figures. Every function reads saved results (results/) or the processed data and
writes <name>.pdf (vector, for LaTeX) and <name>.png to results/figures/.

Colours: one fixed colour per detector (never re-assigned), over-reporting = solid line /
filled marker, under-reporting = dashed line / open marker, so identity never relies on
colour alone.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from .attacks import AttackSpec, fit_sensitivity, inject  # noqa: E402
from .config import results_dir  # noqa: E402
from .data import SCENARIO_ORDER, load_processed, measurement_columns  # noqa: E402

COLORS = {
    "physics": "#257de0", "iforest": "#f47230", "pca": "#00b894", "rf": "#f2a600",
    "hgb": "#ee7fac", "layered": "#008a17", "physics+pca": "#6a4ce2", "physics+hgb": "#ec4647",
    "pca+hgb": "#666666",
}
# Benign-only models ported from Junaid's notebooks: shown in the all-detector heatmap (fig14)
# only, so the colour charts keep six fixed hues.
LABELS = {
    "physics": "Physics checks", "iforest": "Isolation Forest", "pca": "PCA (SPE/T$^2$)",
    "rf": "Random Forest", "hgb": "HistGBT", "layered": "Layered (Phys+PCA+GBT)",
    "physics+pca": "Phys+PCA", "physics+hgb": "Phys+GBT", "pca+hgb": "PCA+GBT",
    "ocsvm": "One-Class SVM", "lof": "Local Outlier Factor", "dae": "Dense autoencoder",
    "gru_ae": "GRU autoencoder", "gnn_ae": "Graph autoencoder",
}
MAIN = ["physics", "iforest", "pca", "rf", "hgb", "layered"]
ABLATION = ["physics", "pca", "hgb", "physics+pca", "physics+hgb", "pca+hgb", "layered"]
ALL = ["physics", "iforest", "pca", "ocsvm", "lof", "dae", "gru_ae", "gnn_ae", "rf", "hgb", "layered"]
GROUP_BREAKS = [0.5, 7.5, 9.5]   # physics | benign-only anomaly models | supervised | layered
TYPE_LABELS = {
    "meter_p9": "P9 meter only", "meter_full": "Full bus-9 meter", "bus9_local": "Bus-9 substation",
    "line_flow": "Line 9-4 flow", "network_stealthy": "Network stealthy", "replay": "Replay",
}
TYPES = list(TYPE_LABELS)
SPLIT_LABELS = {"test_familiar": "Familiar workload families", "test_unseen": "Unseen workload families",
                "sealed": "Sealed profiles (NW05, NW06)"}
SCEN_LABELS = {"clean": "Baseline", "load_step_plus10": "+10% step", "load_step_minus15": "-15% step",
               "load_ramp_plus10": "+10% ramp"}
SEQ = LinearSegmentedColormap.from_list(
    "blue_seq", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
INK, INK2 = "#191919", "#666666"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
COL1, COL2 = 3.5, 7.16  # IEEE single / double column width (inches)


def _save(fig, cfg, name):
    out = results_dir(cfg, "figures")
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    print(f"  wrote figures/{name}.pdf/.png")


def _load_tables(cfg):
    tab = results_dir(cfg, "tables")
    return {n: pd.read_csv(tab / f"{n}.csv") for n in
            ["main_results", "per_attack_recall", "fpr_by_scenario", "fpr_by_profile",
             "physics_family_rates", "events", "seen_vs_unseen", "recall_by_type"]}


def _splits(t):
    return [s for s in SPLIT_LABELS if s in set(t["main_results"]["split"])]


# --------------------------------------------------------------------------------- data
def dataset_overview(cfg, df):
    runs = df.drop_duplicates("case_id")
    counts = runs.groupby(["split", "family"], observed=True).size().unstack(fill_value=0)
    order = [s for s in ["fit", "calibration", "test_familiar", "test_unseen", "sealed"] if s in counts.index]
    counts = counts.loc[order]
    fams = list(cfg["data"]["families"])
    fam_col = dict(zip(fams, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.3), gridspec_kw={"width_ratios": [1, 1.4]})
    bottom = np.zeros(len(counts))
    for f in fams:
        if f in counts:
            a.bar(range(len(counts)), counts[f], bottom=bottom, color=fam_col[f], width=0.7,
                  edgecolor="white", linewidth=1, label=f.replace("_", " "))
            bottom += counts[f].to_numpy()
    for i, v in enumerate(bottom):
        a.text(i, v + 1, f"{int(v)}", ha="center", va="bottom", fontsize=7, color=INK)
    a.set_xticks(range(len(counts)), [s.replace("_", "\n") for s in counts.index])
    a.set_ylabel("Runs (4 scenarios per profile)")
    a.set_title("(a) Runs per split and workload family")
    a.legend(frameon=False, fontsize=6.5, loc="upper right")
    a.grid(axis="x", visible=False)
    a.set_ylim(0, max(bottom) * 1.25)
    prof = "NW01"
    styles = {"clean": ("#191919", "-"), "load_step_plus10": ("#257de0", "-"),
              "load_step_minus15": ("#f47230", "--"), "load_ramp_plus10": ("#008a17", ":")}
    for sc in SCENARIO_ORDER:
        r = df[(df["profile"] == prof) & (df["scenario"] == sc)]
        c, ls = styles[sc]
        b.plot(r["time_s"], r["P9_MW"], color=c, ls=ls, lw=1.1, label=SCEN_LABELS[sc])
    b.set_xlabel("Time (s)")
    b.set_ylabel("Bus-9 data-center load P9 (MW)")
    b.set_title(f"(b) Benign scenarios of profile {prof}")
    b.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=6.5)
    _save(fig, cfg, "fig01_dataset_overview")


def physics_benign(cfg, physics_checks, threshold):
    """Benign physics residuals over time (calibration split, start-up included), 0.1 s bins."""
    full = load_processed(cfg, drop_startup=False)
    cal = full[full["split"] == "calibration"]
    z = physics_checks.normalized(cal)
    tbin = (np.floor(cal["time_s"].to_numpy() * 10) / 10).round(1)
    names = {"kcl": "KCL (14 buses)", "identity": "Bus-9 meter identity", "end": "Branch-end S = kVI",
             "loss": "Line-loss consistency"}
    fig, ax = plt.subplots(figsize=(COL1, 2.3))
    for (f, label), col in zip(names.items(), ["#257de0", "#f47230", "#00b894", "#6a4ce2"]):
        s = z[[c for c in z.columns if c.startswith(f)]].max(axis=1).to_numpy()
        q = pd.Series(s).groupby(tbin).quantile(0.99)
        ax.plot(q.index, q.to_numpy(), color=col, lw=1.1, label=label)
    cut = cfg["data"]["startup_cutoff_s"]
    ax.axvspan(0, cut, color="#efefef", zorder=0)
    ax.text(cut / 2 + 0.1, 2e-3, "start-up\n(dropped)", ha="center", fontsize=6.5, color=INK2)
    ax.axhline(threshold, color=INK, lw=0.8, ls="--")
    ax.text(30.8, threshold * 1.5, "physics threshold (1% FPR)", ha="right", fontsize=6.5, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1e5)
    ax.set_xlim(0, 31)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalised residual\n(99th pct. per 0.1 s bin)")
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    _save(fig, cfg, "fig02_physics_benign_residuals")


# ------------------------------------------------------------------------------ attacks
def attack_examples(cfg, df):
    """Temporal shapes (over/under) and replay on one benign run (profile NR09, baseline)."""
    meas = measurement_columns(df)
    fit = df[df["split"] == "fit"]
    h = fit_sensitivity(fit[fit["scenario"] == "clean"], meas)
    true_run = df[df["case_id"] == "NR09__clean"].reset_index(drop=True)
    start = int(np.searchsorted(true_run["time_s"], 6.0))
    stop = start + int(round(cfg["attacks"]["window_s"] / cfg["data"]["sample_period_s"]))
    sl = slice(start - 100, stop + 100)
    t = true_run["time_s"].iloc[sl]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 4, figsize=(COL2, 1.9), sharey=True)
    for ax, shape in zip(axes, ["step", "ramp", "pulse", "replay"]):
        ax.plot(t, true_run["P9_MW"].iloc[sl], color=INK, lw=1.0, label="true")
        if shape == "replay":
            run = true_run.copy()
            inject(run, true_run, AttackSpec("replay", "none", np.nan, "replay"), start, stop, h, meas, cfg, rng)
            ax.plot(t, run["P9_MW"].iloc[sl], color="#6a4ce2", lw=1.2, label="replayed")
        else:
            for d, col, ls in (("over", "#257de0", "-"), ("under", "#f47230", "--")):
                run = true_run.copy()
                inject(run, true_run, AttackSpec("meter_p9", d, 0.2, shape), start, stop, h, meas, cfg, rng)
                ax.plot(t, run["P9_MW"].iloc[sl], color=col, ls=ls, lw=1.2, label=f"{d}-reporting 20%")
        ax.axvspan(true_run["time_s"].iat[start], true_run["time_s"].iat[stop - 1], color="#efefef", zorder=0)
        ax.set_title(shape.capitalize())
        ax.set_xlabel("Time (s)")
    axes[0].set_ylabel("Reported P9 (MW)")
    handles = [plt.Line2D([], [], color=INK, lw=1, label="true"),
               plt.Line2D([], [], color="#257de0", lw=1.2, label="over-reporting (20%)"),
               plt.Line2D([], [], color="#f47230", ls="--", lw=1.2, label="under-reporting (20%)"),
               plt.Line2D([], [], color="#6a4ce2", lw=1.2, label="replayed segment")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    _save(fig, cfg, "fig03_attack_shapes")


def attack_channels(cfg, df):
    """Which channel groups each attack type falsifies (attack catalogue as a matrix)."""
    from .attacks import channel_set
    meas = measurement_columns(df)
    groups = {"P9 meter": lambda c: c == "P9_MW", "I9/V9 meter": lambda c: c in ("I9_RMS", "V9_RMS"),
              "bus-9 line ends": lambda c: (c.startswith(("P9_", "Q9_", "V9_", "I9_"))
                                            and c not in ("P9_MW", "I9_RMS", "V9_RMS")) or c == "BUS09_V_POS_PU",
              "other line ends": lambda c: (c[0] in "PQVI" and "_" in c and not c.startswith(("P9_", "Q9_", "V9_", "I9_"))
                                            and c not in ("P9_MW", "I9_RMS", "V9_RMS") and not c.startswith(("PG", "PSC"))),
              "other bus voltages": lambda c: c.startswith("BUS") and c != "BUS09_V_POS_PU",
              "generator meters": lambda c: c.startswith(("PG", "PSC"))}
    mat = np.zeros((len(TYPES), len(groups)))
    for i, typ in enumerate(TYPES):
        chans = meas if typ == "replay" else channel_set(typ, meas)
        for j, fn in enumerate(groups.values()):
            n_all = sum(fn(c) for c in meas)
            mat[i, j] = sum(fn(c) for c in chans) / max(n_all, 1)
    fig, ax = plt.subplots(figsize=(COL1, 2.0))
    ax.imshow(mat, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if mat[i, j] > 0:
                ax.text(j, i, f"{mat[i, j] * 100:.0f}%" if mat[i, j] < 1 else "all", ha="center", va="center",
                        fontsize=6, color="white" if mat[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(groups)), list(groups), rotation=30, ha="right")
    ax.set_yticks(range(len(TYPES)), [TYPE_LABELS[x] for x in TYPES])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Share of each channel group the attacker falsifies")
    _save(fig, cfg, "fig04_attack_channels")


# ------------------------------------------------------------------------------ results
def fpr_by_scenario(cfg, t):
    f = t["fpr_by_scenario"]
    splits = _splits(t)
    fig, axes = plt.subplots(1, len(splits), figsize=(COL2, 2.2), sharey=True, squeeze=False)
    w = 0.13
    for ax, split in zip(axes[0], splits):
        d = f[f["split"] == split]
        for k, det in enumerate(MAIN):
            v = d[d["detector"] == det].set_index("scenario").reindex(SCENARIO_ORDER)["fpr"] * 100
            ax.bar(np.arange(4) + (k - 2.5) * w, v, width=w * 0.9, color=COLORS[det], label=LABELS[det])
        ax.axhline(cfg["detectors"]["target_fpr"] * 100, color=INK, ls="--", lw=0.8)
        ax.set_xticks(range(4), [SCEN_LABELS[s] for s in SCENARIO_ORDER])
        ax.set_title(SPLIT_LABELS[split])
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("False-positive rate (%)")
    axes[0][-1].legend(frameon=False, fontsize=6, loc="upper right")
    fig.tight_layout()
    _save(fig, cfg, "fig05_fpr_by_scenario")


def fpr_by_family(cfg, t):
    f = t["fpr_by_profile"]
    fam = f.groupby(["family", "detector"])["fpr"].mean().reset_index()
    fams = list(cfg["data"]["families"])
    fig, ax = plt.subplots(figsize=(COL1, 2.2))
    w = 0.13
    for k, det in enumerate(MAIN):
        v = fam[fam["detector"] == det].set_index("family").reindex(fams)["fpr"] * 100
        ax.bar(np.arange(len(fams)) + (k - 2.5) * w, v, width=w * 0.9, color=COLORS[det], label=LABELS[det])
    ax.axhline(cfg["detectors"]["target_fpr"] * 100, color=INK, ls="--", lw=0.8)
    ax.set_xticks(range(len(fams)), [x.replace("_", "\n") for x in fams], fontsize=6)
    ax.axvline(2.5, color=INK2, lw=0.6)
    ax.text(1.0, ax.get_ylim()[1] * 0.95, "in training", ha="center", fontsize=6.5, color=INK2)
    ax.text(3.5, ax.get_ylim()[1] * 0.95, "unseen", ha="center", fontsize=6.5, color=INK2)
    ax.set_ylabel("False-positive rate (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    _save(fig, cfg, "fig06_fpr_by_family")


def recall_vs_size(cfg, t, split):
    pa = t["per_attack_recall"]
    pa = pa[(pa["split"] == split) & (pa["type"] != "replay")]
    agg = pa.groupby(["type", "direction", "size", "detector"]).apply(
        lambda g: np.average(g["recall"], weights=g["rows"]), include_groups=False).rename("recall").reset_index()
    types = [x for x in TYPES if x != "replay"]
    fig, axes = plt.subplots(1, len(types), figsize=(COL2, 2.0), sharey=True)
    for ax, typ in zip(axes, types):
        for det in MAIN:
            for d, ls, mk in (("over", "-", "o"), ("under", "--", "o")):
                s = agg[(agg["type"] == typ) & (agg["direction"] == d) & (agg["detector"] == det)].sort_values("size")
                ax.plot(s["size"] * 100, s["recall"] * 100, color=COLORS[det], ls=ls, marker=mk, ms=3,
                        mfc=COLORS[det] if d == "over" else "white", lw=1.1)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
        ax.set_title(TYPE_LABELS[typ])
        ax.set_xlabel("Attack size (% of P9)")
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("Recall (%)")
    handles = [plt.Line2D([], [], color=COLORS[d], lw=1.6, label=LABELS[d]) for d in MAIN]
    handles += [plt.Line2D([], [], color=INK, ls="-", marker="o", ms=3, label="over-reporting"),
                plt.Line2D([], [], color=INK, ls="--", marker="o", mfc="white", ms=3, label="under-reporting")]
    fig.legend(handles=handles, loc="lower center", ncol=8, frameon=False, fontsize=6, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    _save(fig, cfg, f"fig07_recall_vs_size_{split}")


def _heat(ax, data, xlabels, ylabels, title, vmax=1.0, fmt="{:.0f}"):
    """Annotated heatmap of fractions in [0, vmax]; cells print 100 x value with fmt."""
    ax.imshow(data, cmap=SEQ, vmin=0, vmax=vmax, aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt.format(v * 100), ha="center", va="center", fontsize=6.5,
                        color="white" if v > 0.55 * vmax else INK)
    ax.set_xticks(range(len(xlabels)), xlabels, rotation=30, ha="right")
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.grid(False)
    ax.set_title(title)
    for s in ax.spines.values():
        s.set_visible(False)


def recall_heatmap(cfg, t, split):
    pa = t["per_attack_recall"]
    pa = pa[pa["split"] == split]
    w = lambda g: np.average(g["recall"], weights=g["rows"])  # noqa: E731
    by_type = pa.groupby(["detector", "type"]).apply(w, include_groups=False).unstack()
    by_type = by_type.reindex(index=MAIN, columns=TYPES)
    inj = pa[pa["type"] != "replay"]
    by_dir = inj.groupby(["detector", "direction"]).apply(w, include_groups=False).unstack().reindex(MAIN)
    by_shape = inj.groupby(["detector", "shape"]).apply(w, include_groups=False).unstack()
    by_shape = by_shape.reindex(index=MAIN, columns=["step", "ramp", "pulse"])
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.3), gridspec_kw={"width_ratios": [6, 2, 3]})
    ylab = [LABELS[d] for d in MAIN]
    _heat(axes[0], by_type.to_numpy(), [TYPE_LABELS[x] for x in TYPES], ylab, "(a) Recall (%) by attack type")
    _heat(axes[1], by_dir[["over", "under"]].to_numpy(), ["over", "under"], ylab, "(b) by direction")
    _heat(axes[2], by_shape.to_numpy(), ["step", "ramp", "pulse"], ylab, "(c) by shape")
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.tight_layout()
    _save(fig, cfg, f"fig08_recall_heatmap_{split}")


def roc_curves(cfg, splits):
    sco = results_dir(cfg, "scores")
    fig, axes = plt.subplots(1, len(splits), figsize=(COL2, 2.4), sharey=True, squeeze=False)
    for ax, split in zip(axes[0], splits):
        s = pd.read_parquet(sco / f"{split}.parquet")
        y = s["label"].to_numpy()
        for det in MAIN:
            fpr, tpr, _ = roc_curve(y, s[det].to_numpy())
            ax.plot(np.clip(fpr, 1e-4, 1) * 100, tpr * 100, color=COLORS[det], lw=1.2, label=LABELS[det])
        ax.axvline(cfg["detectors"]["target_fpr"] * 100, color=INK, ls="--", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlim(1e-2, 100)
        ax.set_xlabel("False-positive rate (%)")
        ax.set_title(SPLIT_LABELS[split])
    axes[0][0].set_ylabel("True-positive rate (%)")
    fig.tight_layout()
    fig.legend(handles=axes[0][0].get_lines()[:len(MAIN)], loc="upper center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    _save(fig, cfg, "fig09_roc")


def seen_vs_unseen(cfg, t):
    s = t["seen_vs_unseen"]
    splits = _splits(t)
    fig, axes = plt.subplots(1, len(splits), figsize=(COL2, 2.0), sharey=True, squeeze=False)
    for ax, split in zip(axes[0], splits):
        d = s[s["split"] == split].set_index("detector").reindex(MAIN)
        x = np.arange(len(MAIN))
        ax.bar(x - 0.18, d["event_detection_seen"] * 100, width=0.34, color=[COLORS[m] for m in MAIN],
               edgecolor="white", label="attack kinds seen in training")
        ax.bar(x + 0.18, d["event_detection_unseen"] * 100, width=0.34, color="white",
               edgecolor=[COLORS[m] for m in MAIN], hatch="////", linewidth=1.0, label="unseen attack kinds")
        ax.set_xticks(x, [LABELS[m].split(" (")[0] for m in MAIN], rotation=30, ha="right")
        ax.set_title(SPLIT_LABELS[split])
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("Attack windows detected (%)")
    fig.tight_layout()
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=INK2, label="attack kinds seen in training"),
                        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=INK2, hatch="////",
                                      label="attack kinds unseen in training")],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    _save(fig, cfg, "fig10_seen_vs_unseen")


def layer_ablation(cfg, t):
    m = t["main_results"]
    splits = _splits(t)
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.2))
    x = np.arange(len(ABLATION))
    for k, split in enumerate(splits):
        d = m[m["split"] == split].set_index("detector").reindex(ABLATION)
        off = (k - (len(splits) - 1) / 2) * 0.38
        style = dict(width=0.36, color=[COLORS[a] for a in ABLATION], edgecolor="white")
        if k:
            style.update(color="white", edgecolor=[COLORS[a] for a in ABLATION], hatch="////")
        axes[0].bar(x + off, d["recall"] * 100, label=SPLIT_LABELS[split], **style)
        axes[1].bar(x + off, d["fpr"] * 100, label=SPLIT_LABELS[split], **style)
    axes[0].set_ylabel("Recall (%)")
    axes[1].set_ylabel("False-positive rate (%)")
    axes[1].axhline(cfg["detectors"]["target_fpr"] * 100, color=INK, ls="--", lw=0.8)
    for ax, ttl in zip(axes, ["(a) Recall", "(b) False alarms on benign runs"]):
        ax.set_xticks(x, [LABELS[a].split(" (")[0] for a in ABLATION], rotation=30, ha="right")
        ax.set_title(ttl)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=INK2, label=SPLIT_LABELS[splits[0]])] +
               ([plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=INK2, hatch="////",
                               label=SPLIT_LABELS[splits[1]])] if len(splits) > 1 else []),
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    _save(fig, cfg, "fig11_layer_ablation")


def detection_delay(cfg, t):
    """Share of injection-attack windows detected within a given delay (replay excluded)."""
    ev = t["events"]
    ev = ev[ev["type"] != "replay"]
    splits = _splits(t)
    grid = np.linspace(0, cfg["attacks"]["window_s"] * 1000, 301)
    fig, axes = plt.subplots(1, len(splits), figsize=(COL2, 2.1), sharey=True, squeeze=False)
    for ax, split in zip(axes[0], splits):
        for det in MAIN:
            e = ev[(ev["detector"] == det) & (ev["split"] == split)]
            d = np.where(e["detected"], e["delay_s"] * 1000, np.inf)
            ax.plot(grid, [(d <= g).mean() * 100 for g in grid], color=COLORS[det], lw=1.3, label=LABELS[det])
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlim(0, grid[-1])
        ax.set_xticks([0, 10, 20, 50, 100, 200, 500, 1000], ["0", "10", "20", "50", "100", "200", "500", "1000"])
        ax.set_xlabel("Delay after attack onset (ms)")
        ax.set_title(SPLIT_LABELS[split])
    axes[0][0].set_ylabel("Attack windows detected (%)")
    fig.tight_layout()
    fig.legend(handles=axes[0][0].get_lines(), loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.0))
    _save(fig, cfg, "fig12_detection_delay")


def physics_breakdown(cfg, t, split):
    f = t["physics_family_rates"]
    f = f[f["split"] == split].set_index("type").reindex(TYPES)
    cols = ["kcl", "identity", "end", "loss"]
    fig, ax = plt.subplots(figsize=(COL1, 2.2))
    _heat(ax, f[cols].to_numpy(), ["KCL", "Meter\nidentity", "Branch-end\nS=kVI", "Line\nloss"],
          [TYPE_LABELS[x] for x in TYPES], "Falsified rows flagged by each check family (%)")
    ax.set_xticklabels(["KCL", "Meter\nidentity", "Branch-end\nS=kVI", "Line\nloss"], rotation=0, ha="center")
    _save(fig, cfg, f"fig13_physics_breakdown_{split}")


def all_detectors(cfg, t, split):
    """Every detector on one page: recall by attack type, AUC, and benign false alarms by
    workload family. Rows are grouped: physics | benign-only anomaly models | supervised | layered."""
    dets = [d for d in ALL if d in set(t["main_results"]["detector"])]
    pa = t["per_attack_recall"]
    pa = pa[pa["split"] == split]
    w = lambda g: np.average(g["recall"], weights=g["rows"])  # noqa: E731
    by_type = pa.groupby(["detector", "type"]).apply(w, include_groups=False).unstack()
    by_type = by_type.reindex(index=dets, columns=TYPES)
    m = t["main_results"]
    m = m[m["split"] == split].set_index("detector").reindex(dets)
    fp = t["fpr_by_profile"]
    fp = fp[fp["split"] == split]
    fams = [f for f in cfg["data"]["families"] if f in set(fp["family"])]
    by_fam = fp.groupby(["detector", "family"])["fpr"].mean().unstack().reindex(index=dets, columns=fams)
    fpr_max = 5 * cfg["detectors"]["target_fpr"]
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 0.22 * len(dets) + 1.1),
                             gridspec_kw={"width_ratios": [7, 1.2, 1.4 * (len(fams) + 1)]})
    ylab = [LABELS[d] for d in dets]
    rec = np.column_stack([by_type.to_numpy(), m["recall"].to_numpy()])
    _heat(axes[0], rec, [TYPE_LABELS[x] for x in TYPES] + ["All attacks"], ylab, "(a) Row recall (%) by attack type")
    _heat(axes[1], m[["auc"]].to_numpy(), ["AUC"], ylab, "(b) AUC x100")
    fpr = np.column_stack([by_fam.to_numpy(), m["fpr"].to_numpy()])
    _heat(axes[2], fpr, [f.replace("_", " ") for f in fams] + ["All benign"], ylab,
          f"(c) Benign FPR (%), scale 0-{fpr_max * 100:.0f}", vmax=fpr_max, fmt="{:.1f}")
    for ax in axes:
        for y in GROUP_BREAKS:
            if y < len(dets):
                ax.axhline(y, color="white", lw=2.0)
    for ax in axes[1:]:
        ax.set_yticklabels([])
        ax.tick_params(left=False)
    axes[2].set_xticklabels([f.replace("_", "\n") for f in fams] + ["All\nbenign"], rotation=0, ha="center")
    fig.suptitle(SPLIT_LABELS[split], fontsize=8.5, y=1.0)
    fig.tight_layout(w_pad=0.6)
    _save(fig, cfg, f"fig14_all_detectors_{split}")


def make_all(cfg, physics_checks=None):
    t = _load_tables(cfg)
    splits = _splits(t)
    df = load_processed(cfg)
    with open(results_dir(cfg, "artifacts") / "thresholds.json", encoding="utf-8") as fh:
        thr = json.load(fh)["thresholds"]
    dataset_overview(cfg, df)
    if physics_checks is None:
        from .physics import PhysicsChecks
        physics_checks = PhysicsChecks().fit(df[df["split"] == "fit"])
    physics_benign(cfg, physics_checks, thr["physics"])
    attack_examples(cfg, df)
    attack_channels(cfg, df)
    fpr_by_scenario(cfg, t)
    fpr_by_family(cfg, t)
    for split in splits:
        recall_vs_size(cfg, t, split)
        recall_heatmap(cfg, t, split)
        physics_breakdown(cfg, t, split)
        all_detectors(cfg, t, split)
    roc_curves(cfg, splits)
    seen_vs_unseen(cfg, t)
    layer_ablation(cfg, t)
    detection_delay(cfg, t)
