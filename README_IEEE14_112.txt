IEEE 14-BUS PSCAD DATASET -- USER GUIDE
=====================================

1. OVERVIEW
This archive is intended to contain 112 legitimate PSCAD simulation runs
from 28 workload recordings, with four operating scenarios per recording.
The study uses an IEEE 14-bus system with an AI workload at Bus 9.
The archive is a collection of simulation outputs, not a single ML-ready CSV.

2. DIRECTORY STRUCTURE
IEEE14_112_dataset/
  manifest/       Metadata and simulation manifest files; inspect for definitions.
  inventory.json  Inventory of packaged files; inspect its fields before use.
  runs/           One folder per recording/scenario combination.

Expected recording groups (from the folder listing):
  CAL01-CAL04 :  4 recordings x 4 scenarios = 16 runs
  NF01-NF02   :  2 recordings x 4 scenarios =  8 runs
  NR01-NR16   : 16 recordings x 4 scenarios = 64 runs
  NW01-NW06   :  6 recordings x 4 scenarios = 24 runs
  Total       : 28 recordings, 112 runs

Scenarios:
  clean             Normal workload, no additional imposed load event.
  load_ramp_plus10  Gradual 10% load increase.
  load_step_minus15 Sudden 15% load decrease.
  load_step_plus10  Sudden 10% load increase.
All four scenario types are benign, including the load disturbances.

3. HOW TO USE THE DATASET
  a. Download the ZIP and extract all contents to a local directory.
  b. Read the manifest files and inventory.json before reading simulation data.
  c. Verify that all 112 expected run folders exist and each contains the
     required output and channel metadata. Check for incomplete runs.
  d. Inspect one run to identify its actual output format, timestamps, units,
     and channel ordering. If PSCAD outputs are split across files, use their
     metadata to decode channels and align the files by time before combining.
  e. Extract the relevant bus and branch measurement channels. The existing
     project targets 94 raw measurement features; verify the channel mapping
     before assuming that all 94 are present and correctly aligned.
  f. Build a unified table (CSV or Parquet) with recording_id, run_id,
     scenario, time_s, benign label (0), and verified measurement features.
     Keep metadata columns separate from ML inputs.
  g. Check duplicate rows, missing values, time alignment, channel units,
     sampling interval, and scenario event timing before analysis.
  h. Preserve the original raw archive. Save processed tables separately.

4. IMPORTANT FOR MACHINE LEARNING
  - All original runs are benign. They do not provide a positive cyberattack
    class; a separately documented, labeled test dataset is needed for
    supervised cyberattack detection and evaluation of attack recall.
  - Load disturbances should be retained as benign examples to assess false
    alarms under realistic operating changes.
  - Split data by underlying workload recording, not randomly by individual
    time samples. Keep all four scenarios of a recording in the same split.
  - Honor any existing reserved calibration or holdout assignments in the
    project manifest/protocol. Do not fit models or preprocessing on holdouts.
  - The simulation time step and exported measurement sampling interval may
    differ. Verify timestamps before selecting snapshots or downsampling.

5. VERIFICATION STATUS
This guide is based on the project description and visible archive folder
listings, not inspection of the actual ZIP contents. The counts are expected
counts; file integrity, exact channel mapping, output formats, units, and
manifest field definitions must be verified after extraction. The meaning of
recording-group prefixes and official split assignments should be taken from
the manifest or the project owner, not inferred from folder names.
