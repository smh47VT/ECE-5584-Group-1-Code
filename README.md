# Telling False Data Injection Apart from AI Data-Center Load Swings: Physics Checks vs. Machine Learning on a PSCAD IEEE 14-Bus Grid

**Course:** ECE 5584 Network Security, Virginia Tech (Fall 2026), Group 1
**Team:** Homa, Junaid, Sulaiman <!-- TODO: full names -->
**Track:** Research track

---

## 1. Overview

An AI data center at bus 9 of an IEEE 14-bus grid draws a power profile that swings quickly and often. A grid operator must tell these
legitimate swings apart from **false data injection (FDI)**, where an attacker falsifies *reported* measurements while the physical grid runs normally.

This repository holds the complete, reproducible experiment:

1. **Benign data.** 112 PSCAD simulation runs. They cover 28 AI-workload profiles x 4 legitimate scenarios: baseline, +10 % step, -15 % step and +10 % ramp. Each run has 176 measurement channels sampled every 10 ms.
2. **Attacks, reproduced in code.** The archive has no attacks, so we inject them into copies of the benign runs. There are 6 attack types:
   - single meter
   - full meter
   - bus-9 substation
   - single line
   - network-wide stealthy (*a = Hc*)
   - replay

   The five injection types come in **over-reporting and under-reporting** forms, 6 sizes (1-50 % of the data-center load) and 3 temporal shapes (step, ramp, pulse). Together with replay, that gives 181 attack variants.
3. **Detectors.** All are thresholded at 1 % false-positive rate (FPR) on benign calibration data:
   - **Physics consistency checks:** 72 checks covering KCL at all 14 buses, the bus-9 meter identity, the branch-end S = kVI identity and line-loss consistency.
   - **Benign-only anomaly models** (fitted on benign data only, no attack labels): Isolation Forest, PCA (SPE / T^2), and five models contributed by Junaid: One-Class SVM, Local Outlier Factor, a dense autoencoder, a GRU sequence autoencoder (the only temporal model, 200 ms window) and a graph autoencoder over the 14-bus topology.
   - **Supervised classifiers:** Random Forest and HistGradientBoosting, trained on "common" attacks only.
   - **A layered system:** physics OR PCA OR HistGBT, plus every pairwise ablation.
4. **Evaluation.** Two test sets: held-out profiles of *familiar* workload families, and two workload families that are *unseen* in training. We report:
   - recall, FPR, precision, F1 and ROC-AUC
   - event detection and detection delay
   - recall per attack type, direction, size and shape
   - FPR per benign scenario and per workload family
   - seen vs. unseen attack kinds

## 2. Repository structure

```
ECE-5584-Group-1-Code/
|-- README.md               this file
|-- requirements.txt        pinned Python environment
|-- config.yaml             every experiment parameter (seed, splits, attacks, detectors)
|-- prepare_data.py         step 1: verify the PSCAD archive, cache one parquet table
|-- run_experiment.py       step 2: attacks, training, calibration, scoring, tables
|-- make_figures.py         step 3: all report figures from saved results
|-- run_all.py              steps 1-3 in one command
|-- fdi/                    the library (one concern per module)
|   |-- config.py           config loading, seeding, paths
|   |-- data.py             archive reading, integrity checks, channel definitions
|   |-- physics.py          physics consistency checks
|   |-- attacks.py          FDI attack catalogue and injection
|   |-- detectors.py        physics / IF / PCA / OC-SVM / LOF / RF / HistGBT / layered
|   |-- neural.py           PyTorch autoencoders: dense, GRU, graph (CPU)
|   |-- evaluate.py         metrics and LaTeX tables
|   `-- figures.py          figure functions
|-- notebooks/junaid/      Junaid's original exploratory notebooks (archived, cleaned; Section 6)
|-- README_IEEE14_112*.txt  dataset documentation from the dataset author (Homa)
|-- IEEE14_112_dataset/     the dataset (NOT in git; see Section 6)
|-- data/processed/         parquet cache (generated, not in git)
`-- results/                generated outputs
    |-- tables/             CSV + LaTeX (.tex, booktabs) tables
    |-- figures/            figNN_*.pdf (vector, for LaTeX) and .png
    |-- artifacts/          thresholds, sensitivity vector, physics constants, timing
    `-- scores/             per-row detector scores (input to the figures; not in git)
```

## 3. System requirements

| Item | Requirement |
|---|---|
| OS | Tested on Windows 11 (24H2). Linux/macOS are expected to work (pure Python, no OS-specific code). |
| Python | **3.12** (tested with 3.12.10). Python 3.13+ is untested; pinned wheels may not exist. |
| GPU | Not needed. Everything runs on CPU. |
| RAM | 8 GB minimum, 16 GB recommended. The cached table is ~0.5 GB in memory. |
| Disk | ~5.2 GB for the extracted dataset, plus ~0.5 GB cache and results (plus 3 GB if you keep the ZIP). |
| Runtime | Total about **3.5 minutes** on a recent laptop: data preparation ~25 s (first run only), experiment ~3 min (the GRU autoencoder alone trains for ~2 min), figures ~25 s. |

## 4. Setup (exact commands)

Windows PowerShell:

```powershell
git clone https://github.com/smh47VT/ECE-5584-Group-1-Code.git
cd ECE-5584-Group-1-Code
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux / macOS:

```bash
git clone https://github.com/smh47VT/ECE-5584-Group-1-Code.git
cd ECE-5584-Group-1-Code
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

The commands below use `python`. Activate the venv first: `.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` on Linux/macOS. Alternatively, call the venv's interpreter directly.

## 5. Data

- **Dataset:** IEEE 14-bus PSCAD dataset, 112 benign runs (`IEEE14_112_dataset.zip`, 2.9 GB). It was generated by team member Homa in PSCAD/EMTDC.
- **Download:** https://virginiatech-my.sharepoint.com/:u:/g/personal/junaid25_vt_edu/IQAWSenwo1LbS7GCK7hSM9HXAfgJ9Cn01d_anBRIXxObHl8?e=fLY9XV&xsdata=MDV8MDJ8c21oNDdAdnQuZWR1fGM3ODI5ODYwMjEzZDQ2N2NiMzFmMDhkZjUyZDc5ODcxfDYwOTU2ODg0MTBhZDQwZmE4NjNkNGYzMmMxZTNhMzdhfDB8MHw2MzkzMjA3NTgzNDk5NjAzODB8VW5rbm93bnxUV0ZwYkdac2IzZDhleUpGYlhCMGVVMWhjR2tpT25SeWRXVXNJbFlpT2lJd0xqQXVNREF3TUNJc0lsQWlPaUpYYVc0ek1pSXNJa0ZPSWpvaVRXRnBiQ0lzSWxkVUlqb3lmUT09fDB8fHw%3d&sdata=RXZyUEVyQ1N6NDhmMVFQam53dXA0ZHByRG1qOFRodEhJQjFpaE1hSm11MD0%3d The data is not stored in this repository because it is too large.
- **Where to put it:** extract the ZIP into the repository root so that you have `IEEE14_112_dataset/manifest/`, `IEEE14_112_dataset/runs/` and `IEEE14_112_dataset/inventory.json`. To use another location, set `paths.dataset_root` in `config.yaml`.
- **What is used:** for every run, two files:
  - `organized_csv/*_All14Buses_20Branches.csv`: bus voltage magnitudes, and branch P/Q and raw V/I at each measured line end
  - `organized_csv/*_FullRaw_AllChannels.csv`: the bus-9 meter (P9, V9, I9), the generator and synchronous-condenser meters, and the workload signal `DC_SCALE`, which is used for description only

  The raw PSCAD `.out` files are not needed.
- **Splits:** these come from `manifest/ieee14_112_packaging_manifest.csv`. A whole workload profile, with all four scenarios, belongs to one split:
  - fit: 12 profiles / 48 runs
  - calibration: 4 / 16
  - test_familiar: 4 / 16
  - test_unseen: 6 / 24 (the feature-forecasting and image-classification families never appear in fit or calibration)
  - sealed: NW05 and NW06 / 8 runs. The manifest reserves these for the sealed evaluation, and they are used only with `--sealed`.
- **Preprocessing** (`prepare_data.py`):
  1. Verify 112 runs x 3101 rows, a 10 ms time step, no NaNs, all attack labels = 0 and the FDI gain = 1.
  2. Check that `P9_4_PU == P9_4_TRUE`.
  3. Keep 176 measurement channels.
  4. Write `data/processed/ieee14_112.parquet` and a check report, `data/processed/data_checks.json`.

  Rows before **t = 2.0 s** (PSCAD start-up transient) are dropped by every later step (see Fig. 2).

## 6. How to run (exact commands, in order)

```powershell
python prepare_data.py            # 1. verify + cache the dataset   (~25 s, once)
python run_experiment.py          # 2. attacks, training, thresholds, scores, tables (~3 min)
python make_figures.py            # 3. figures                       (~25 s)
```

Or all at once:

```powershell
python run_all.py
```

Optional flags:
- `python run_experiment.py --sealed` adds the sealed NW05/NW06 evaluation. Run it only once the method is frozen.
- `python run_experiment.py --tables-only` rebuilds the tables from the saved scores without retraining.

**Junaid's original notebooks (optional, not needed for any result).** `notebooks/junaid/` keeps the exploratory notebooks in which the five extra anomaly models were first built (benign false-alarm study only). They were cleaned for this repository: repo-relative paths, the seed from `config.yaml` (5584), deterministic PyTorch, ASCII text and cleared outputs. They need Jupyter, which is not pinned in `requirements.txt` (`python -m pip install jupyterlab`). Open them from `notebooks/junaid/` and run `00_shared_preprocessing.ipynb` first; every output goes to the git-ignored `notebooks/junaid/work/`. The maintained versions of these models are in `fdi/detectors.py` and `fdi/neural.py` and are evaluated by `run_experiment.py`.

## 7. Reproducing the results

| Report item | Command | Output |
|---|---|---|
| Dataset overview (splits, benign scenarios) | `python make_figures.py` | `results/figures/fig01_dataset_overview.pdf` |
| Benign physics residuals and start-up cutoff | `python make_figures.py` | `results/figures/fig02_physics_benign_residuals.pdf` |
| Attack shapes (over / under, replay) | `python make_figures.py` | `results/figures/fig03_attack_shapes.pdf` |
| Attack catalogue: channels falsified per type | `python make_figures.py` | `results/figures/fig04_attack_channels.pdf` |
| FPR per benign scenario | `python run_experiment.py` + `python make_figures.py` | `results/figures/fig05_fpr_by_scenario.pdf`, `results/tables/fpr_by_scenario.csv` |
| FPR per workload family | same | `results/figures/fig06_fpr_by_family.pdf`, `results/tables/fpr_by_profile.csv` |
| Recall vs. attack size, over / under | same | `results/figures/fig07_recall_vs_size_{test_familiar,test_unseen}.pdf` |
| Recall by attack type, direction and shape | same | `results/figures/fig08_recall_heatmap_*.pdf`, `results/tables/recall_by_type_*.tex` |
| All 11 detectors: recall by type, AUC, benign FPR by family | same | `results/figures/fig14_all_detectors_{test_familiar,test_unseen}.pdf` |
| ROC curves | same | `results/figures/fig09_roc.pdf` |
| Seen vs. unseen attack kinds | same | `results/figures/fig10_seen_vs_unseen.pdf`, `results/tables/seen_vs_unseen.csv` |
| Layered-system ablation | same | `results/figures/fig11_layer_ablation.pdf` |
| Detection delay | same | `results/figures/fig12_detection_delay.pdf`, `results/tables/events.csv` |
| Which physics check catches which attack | same | `results/figures/fig13_physics_breakdown_*.pdf`, `results/tables/physics_family_rates.csv` |
| Main results table | `python run_experiment.py` | `results/tables/main_results_{test_familiar,test_unseen}.tex`, `main_results.csv` |
| Per-attack recall (all 181 variants) | `python run_experiment.py` | `results/tables/per_attack_recall.csv` |

## 8. Expected output

`run_experiment.py` prints the calibration FPR of every detector (~ 0.010) and then the main table. Values from the reference run, rounded:

| split | detector | recall | FPR | precision | F1 | AUC |
|---|---|---|---|---|---|---|
| test_familiar | physics | 0.921 | 0.010 | 0.972 | 0.946 | 0.958 |
| test_familiar | lof | 0.538 | 0.017 | 0.935 | 0.683 | 0.851 |
| test_familiar | gru_ae | 0.430 | 0.008 | 0.905 | 0.583 | 0.853 |
| test_familiar | rf | 0.741 | 0.016 | 0.952 | 0.833 | 0.931 |
| test_familiar | layered | 0.916 | 0.010 | 0.975 | 0.944 | 0.957 |
| test_unseen | physics | 0.922 | 0.003 | 0.991 | 0.955 | 0.958 |
| test_unseen | lof | 0.568 | 0.001 | 0.997 | 0.723 | 0.877 |
| test_unseen | gru_ae | 0.416 | 0.003 | 0.932 | 0.575 | 0.889 |
| test_unseen | rf | 0.766 | 0.001 | 0.997 | 0.866 | 0.956 |
| test_unseen | layered | 0.916 | 0.001 | 0.997 | 0.955 | 0.958 |

Results are deterministic: the fixed seed is in `config.yaml`, and a second run reproduces every table byte for byte (PyTorch runs deterministically on CPU). The full table, with all 16 detectors and ablations, is in `results/tables/main_results.csv`. Figures go to `results/figures/` (18 PDF + 18 PNG).

## 9. Configuration

Every parameter lives in `config.yaml`. The most important ones:

| Key | Meaning |
|---|---|
| `seed` | global seed (attack placement, models) |
| `data.startup_cutoff_s` | start-up transient cut (2.0 s) |
| `data.sealed_profiles` | profiles held back for the sealed evaluation |
| `attacks.sizes / directions / shapes / types` | evaluation attack catalogue |
| `attacks.train.*` | "common" attacks used to train the supervised models |
| `attacks.window_s, gap_s, copies_per_run` | attack window layout and how many attacked copies per run |
| `detectors.target_fpr` | false-positive budget used for every threshold (0.01) |
| `detectors.train_stride / eval_stride` | row subsampling. Do not use multiples of 5: the raw V/I channels have a 5-sample RMS ripple. |
| `detectors.one_class_svm`, `local_outlier_factor`, `dense_autoencoder`, `gru_autoencoder`, `graph_autoencoder` | hyper-parameters of the five models ported from Junaid's notebooks (training-sample size, layers, epochs) |
| `detectors.layered.components` | members of the layered OR system |

To run with a modified configuration, use `python run_all.py --config my_config.yaml`.

## 10. Ethics and legal statement

This repository contains code that *generates* false data injection attacks. The attacks are applied only to **simulated** measurements from a PSCAD model that we built. No real utility data, real control systems or real networks were accessed or targeted.

The attack code edits rows of a table. It has no capability to communicate with any device, protocol or network.

It is provided solely for academic research on detection and defence, and must not be used against real infrastructure. Unauthorized interference with energy delivery systems is illegal (in the U.S., e.g., 18 U.S.C. Sec. 1030 and Sec. 1366).

The repository contains no credentials, secrets or personal data.

## 11. Known issues and limitations

- **Replay attacks are not detected** by any detector. Replayed segments are genuine, physically consistent measurements, and every detector except the GRU autoencoder judges one snapshot at a time. The GRU autoencoder sees 200 ms of history, which is too short to notice a segment copied from 3-10 s earlier (it flags 1-5 % of replay rows). Detecting replay needs temporal or authentication defences such as watermarking or sequence checks.
- **The network-stealthy attack uses a data-driven sensitivity vector** (least squares on benign runs). It satisfies every linear check exactly, but only approximately satisfies the nonlinear ones (S = kVI, line losses). Physics therefore catches 64 % of these rows. A perfectly informed attacker would be caught less often.
- **Measurements are used exactly as PSCAD exports them.** No sensor error model is applied.
- **KCL at buses with unmetered loads** uses constant pseudo-loads. This is valid here because only the bus-9 load changes in the dataset.
- **Aliasing pitfall:** do not subsample with a stride that is a multiple of 5 (see `config.yaml`). `run_experiment.py` refuses such strides.
- **Dataset download link** is still to be added (Section 5).

## 12. Third-party credits

- **Team contributions:** Homa built the PSCAD dataset. Junaid built the benign-only anomaly study (One-Class SVM, Local Outlier Factor, dense / GRU / graph autoencoders; notebooks in `notebooks/junaid/`), which `fdi/detectors.py` and `fdi/neural.py` port into the shared pipeline. Sulaiman built the attack generator, the physics checks, the supervised and layered detectors and the evaluation pipeline.
- **Dataset:** PSCAD/EMTDC IEEE 14-bus simulation by Homa (team member). It is documented in `README_IEEE14_112*.txt`. The bus-9 workload is driven by recorded AI-workload power profiles. <!-- TODO: cite the workload source used by the dataset author -->
- **IEEE 14-bus test system:** University of Washington Power Systems Test Case Archive.
- **Software:**
  - NumPy, pandas, SciPy, PyArrow, PyYAML
  - scikit-learn (Pedregosa et al., JMLR 12, 2011)
  - PyTorch (Paszke et al., NeurIPS 2019), CPU build
  - Matplotlib

  See `requirements.txt` for exact versions.
- **AI tool disclosure:** code and documentation were developed with assistance from Claude (Anthropic) through Claude Code. The team reviewed and ran all code and is responsible for its content.
