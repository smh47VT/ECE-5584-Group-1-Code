"""Step 2: build attacks, train/calibrate all detectors, score the test splits, write tables.

Usage:  python run_experiment.py [--config config.yaml] [--sealed] [--tables-only]

--sealed  also evaluates the sealed profiles NW05/NW06 (manifest: reserved for the final,
          sealed evaluation). Leave it off during development.

Outputs (results/):
  scores/<split>.parquet     per-row scores of every detector + labels (input for figures)
  scores/<split>_windows.csv one row per attack window (type, direction, size, shape, ...)
  tables/*.csv, tables/*.tex main results, per-attack recall, FPR by scenario, ablation, ...
  artifacts/*.json|csv       thresholds, sensitivity vector h, physics check constants, timing
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from fdi import attacks as A
from fdi import detectors as D
from fdi import evaluate as E
from fdi.config import load_config, results_dir, set_seed
from fdi.data import SPLIT_ORDER, load_processed, measurement_columns

META = ["case_id", "profile", "scenario", "split", "family", "time_s", "copy", "label", "window_id"]
SPLIT_SEED_OFFSET = {"fit": 1, "test_familiar": 2, "test_unseen": 3, "sealed": 4}


def stride_mask(df: pd.DataFrame, stride: int, dt: float) -> np.ndarray:
    """True for every `stride`-th sample (aligned on the time grid, identical across runs)."""
    if stride > 1 and stride % 5 == 0:
        raise ValueError("stride is a multiple of the 5-sample RMS ripple period (aliasing); see config.yaml")
    k = np.rint(df["time_s"].to_numpy() / dt).astype(np.int64)
    return k % max(stride, 1) == 0


def thin(df: pd.DataFrame, stride: int, dt: float) -> pd.DataFrame:
    """Keep every `stride`-th sample."""
    return df[stride_mask(df, stride, dt)].reset_index(drop=True)


def score_rows(det, full: pd.DataFrame, keep: np.ndarray, meas: list[str]) -> np.ndarray:
    """Score the kept rows. Temporal detectors (GRU) read the full-resolution history."""
    if getattr(det, "temporal", False):
        return det.score_at(full, meas, np.flatnonzero(keep))
    return det.score(full[keep].reset_index(drop=True), meas)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--sealed", action="store_true", help="also evaluate the sealed NW05/NW06 profiles")
    ap.add_argument("--tables-only", action="store_true",
                    help="rebuild tables from saved scores without retraining")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.tables_only:
        write_tables(cfg, ["test_familiar", "test_unseen"] + (["sealed"] if args.sealed else []))
        return
    seed = cfg["seed"]
    set_seed(seed)
    dcfg, det_cfg = cfg["data"], cfg["detectors"]
    dt, fpr = dcfg["sample_period_s"], det_cfg["target_fpr"]
    art, tab, sco = results_dir(cfg, "artifacts"), results_dir(cfg, "tables"), results_dir(cfg, "scores")

    df = load_processed(cfg)
    meas = measurement_columns(df)
    splits = {s: df[df["split"] == s].reset_index(drop=True) for s in SPLIT_ORDER}
    eval_splits = ["test_familiar", "test_unseen"] + (["sealed"] if args.sealed else [])
    print(f"{len(meas)} measurement channels; runs per split:",
          {s: splits[s]['case_id'].nunique() for s in SPLIT_ORDER})

    # 1. attacker model: sensitivity of every channel to the bus-9 load (clean fit runs only)
    fit = splits["fit"]
    h = A.fit_sensitivity(fit[fit["scenario"] == "clean"], meas)
    h.rename("dz_dP9").to_csv(art / "sensitivity_h.csv")

    # 2. supervised training set: fit runs + attacked copies with the 'common' attacks
    frames, train_windows = A.attack_split(fit, A.catalogue(cfg, training=True),
                                           cfg["attacks"]["copies_per_run"]["train"], h, meas, cfg,
                                           seed + SPLIT_SEED_OFFSET["fit"])
    train = thin(pd.concat(frames, ignore_index=True), det_cfg["train_stride"], dt)
    benign_fit = train[train["copy"] == 0]
    train_windows.to_csv(art / "train_windows.csv", index=False)
    print(f"training rows: {len(train)} ({train['label'].mean():.1%} falsified), "
          f"benign fit rows: {len(benign_fit)}")

    # 3. fit detectors (physics and the temporal GRU on full-resolution benign fit data,
    #    every other model on the thinned rows)
    dets, timing = D.build(cfg), {}
    for name, det in dets.items():
        t0 = time.perf_counter()
        full_res = name == "physics" or getattr(det, "temporal", False)
        det.fit(fit if full_res else benign_fit, meas, train)
        timing[name] = {"fit_s": time.perf_counter() - t0}
        print(f"  fitted {name:8s} in {timing[name]['fit_s']:.1f} s")
    dets["physics"].checks.summary().to_csv(art / "physics_checks.csv")
    with open(art / "physics_params.json", "w", encoding="utf-8") as fh:
        json.dump(dets["physics"].checks.params, fh, indent=2)
    if hasattr(dets["pca"], "pca"):
        timing["pca"]["n_components"] = int(dets["pca"].pca.n_components_)

    # 4. thresholds on benign calibration rows
    cal_full = splits["calibration"]
    cal_keep = stride_mask(cal_full, det_cfg["eval_stride"], dt)
    cal_scores = {n: score_rows(d, cal_full, cal_keep, meas) for n, d in dets.items()}
    thresholds = {n: D.calibrate(s, fpr) for n, s in cal_scores.items()}
    comps = cfg["detectors"]["layered"]["components"]
    combos = [c for c in D.layered_combos(comps) if len(c) > 1]
    lthr = D.layered_thresholds(cal_scores, combos, fpr)
    names = {D.combo_name(c): ("layered" if len(c) == len(comps) else D.combo_name(c)) for c in combos}
    cal_fpr = {n: float(np.mean(cal_scores[n] > thresholds[n])) for n in dets}
    for key, name in names.items():
        thresholds[name] = 1.0
        cal_fpr[name] = float(np.mean(D.layered_score(cal_scores, lthr[key]) > 1.0))
    with open(art / "thresholds.json", "w", encoding="utf-8") as fh:
        json.dump({"target_fpr": fpr, "thresholds": thresholds, "layered_components": lthr,
                   "calibration_fpr": cal_fpr}, fh, indent=2)
    print("calibration FPR:", {k: round(v, 4) for k, v in cal_fpr.items()})

    # 5. score the evaluation splits
    for split in eval_splits:
        frames, windows = A.attack_split(splits[split], A.catalogue(cfg),
                                         cfg["attacks"]["copies_per_run"]["eval"], h, meas, cfg,
                                         seed + SPLIT_SEED_OFFSET[split])
        X_full = pd.concat(frames, ignore_index=True)
        keep = stride_mask(X_full, det_cfg["eval_stride"], dt)
        X = X_full[keep].reset_index(drop=True)
        scores = X[META].copy()
        raw = {}
        for name, det in dets.items():
            t0 = time.perf_counter()
            raw[name] = score_rows(det, X_full, keep, meas)
            timing[name][f"score_us_per_row_{split}"] = 1e6 * (time.perf_counter() - t0) / len(X)
            scores[name] = raw[name]
        for key, name in names.items():
            scores[name] = D.layered_score(raw, lthr[key])
        fam = dets["physics"].checks.family_scores(X)
        for col in fam.columns:
            scores[f"phys_{col}"] = fam[col].to_numpy()
        scores.to_parquet(sco / f"{split}.parquet", index=False)
        windows.to_csv(sco / f"{split}_windows.csv", index=False)
        print(f"  scored {split}: {len(X)} rows, {len(windows)} attack windows")

    with open(art / "timing.json", "w", encoding="utf-8") as fh:
        json.dump(timing, fh, indent=2)
    write_tables(cfg, eval_splits)


def write_tables(cfg: dict, eval_splits: list[str]) -> None:
    """Recompute every table from the saved scores (no retraining)."""
    sco, tab, art = results_dir(cfg, "scores"), results_dir(cfg, "tables"), results_dir(cfg, "artifacts")
    with open(art / "thresholds.json", encoding="utf-8") as fh:
        thresholds = json.load(fh)["thresholds"]
    main_rows, per_attack, fpr_sc, fpr_prof, fam_rates, events = [], [], [], [], [], []
    for split in eval_splits:
        scores = pd.read_parquet(sco / f"{split}.parquet")
        windows = pd.read_csv(sco / f"{split}_windows.csv")
        s = E.summary(scores, windows, thresholds)
        s.insert(0, "split", split)
        main_rows.append(s)
        for frame, out in ((E.per_attack_recall(scores, windows, thresholds), per_attack),
                           (E.fpr_by_scenario(scores, thresholds), fpr_sc),
                           (E.fpr_by_profile(scores, thresholds), fpr_prof),
                           (E.physics_family_rates(scores, windows, thresholds["physics"]), fam_rates)):
            frame.insert(0, "split", split)
            out.append(frame)
        for d in thresholds:
            ev = E.event_table(scores, windows, E.alarms(scores, {d: thresholds[d]})[d])
            ev.insert(0, "detector", d)
            ev.insert(0, "split", split)
            events.append(ev)
    main = pd.concat(main_rows, ignore_index=True)
    main.to_csv(tab / "main_results.csv", index=False)
    pd.concat(per_attack, ignore_index=True).to_csv(tab / "per_attack_recall.csv", index=False)
    pd.concat(fpr_sc, ignore_index=True).to_csv(tab / "fpr_by_scenario.csv", index=False)
    pd.concat(fpr_prof, ignore_index=True).to_csv(tab / "fpr_by_profile.csv", index=False)
    pd.concat(fam_rates, ignore_index=True).to_csv(tab / "physics_family_rates.csv", index=False)
    pd.concat(events, ignore_index=True).to_csv(tab / "events.csv", index=False)

    # seen vs unseen attack recall
    pa = pd.concat(per_attack, ignore_index=True)
    ev = pd.concat(events, ignore_index=True)
    seen = (ev.groupby(["split", "detector", "seen"])["detected"].mean().unstack("seen")
            .rename(columns={True: "event_detection_seen", False: "event_detection_unseen"}).reset_index())
    seen.to_csv(tab / "seen_vs_unseen.csv", index=False)

    # LaTeX versions of the headline tables
    for split in eval_splits:
        m = main[main["split"] == split].drop(columns="split")
        E.to_latex(m, tab / f"main_results_{split}.tex",
                   caption=f"Detector performance on {split.replace('_', ' ')} (thresholds at 1\\% FPR on calibration).",
                   label=f"tab:main_{split}")
    by_type = (pa.groupby(["split", "type", "detector"])
               .apply(lambda g: np.average(g["recall"], weights=g["rows"]), include_groups=False)
               .rename("recall").reset_index())
    by_type.to_csv(tab / "recall_by_type.csv", index=False)
    for split in eval_splits:
        # one row per detector (16 detectors would not fit as columns), in pipeline order
        wide = (by_type[by_type["split"] == split].pivot(index="detector", columns="type", values="recall")
                .reindex(index=list(thresholds), columns=cfg["attacks"]["types"]))
        E.to_latex(wide.reset_index(), tab / f"recall_by_type_{split}.tex",
                   caption=f"Row-level recall by attack type ({split.replace('_', ' ')}).",
                   label=f"tab:type_{split}", float_fmt="{:.2f}")
    print(main.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
