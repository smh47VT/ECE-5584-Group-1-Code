IEEE 14-BUS PSCAD DATASET -- 112 RUNS

Workloads and buses
-------------------
Bus 9 is the only bus driven by the AI workload recordings in this dataset.
Its load varies with the selected workload profile. The other buses retain
their standard roles, such as conventional load, generation, or network
connection. Measurements are collected across the network, including at
buses that do not host the AI workload.

The Bus 9 profiles cover reinforcement learning, text generation, image
captioning, feature forecasting, and image classification. Each of the 28
profile IDs has four runs: baseline, +10% load step, -15% load step, and
+10% load ramp. These are all legitimate operating scenarios. Baseline
means no scheduled step or ramp. The workload can still vary over time.

How the groups were defined
---------------------------
The manifest assigns whole workload profiles to groups. Keep all four
scenarios and all snapshots from each source recording in the same group.

Fit (12 profiles, 48 runs)
  NW01-NW02 and NR01-NR02: reinforcement learning
  NW03-NW04 and NR03: text generation
  NR04-NR08: image captioning

Calibration (4 profiles, 16 runs)
  CAL01-CAL02: reinforcement learning
  CAL03-CAL04: text generation

Familiar-family test (6 profiles, 24 runs)
  NW05 and NR09: reinforcement learning
  NW06 and NR10: text generation
  NR11-NR12: image captioning
  These recordings are held out from fitting, and their families appear in
  the fit group. NW05 and NW06 are reserved for the sealed evaluation.

Unseen-family test (6 profiles, 24 runs)
  NF01 and NR13-NR14: feature forecasting
  NF02 and NR15-NR16: image classification
  These workload families are absent from the fit group.

These are the archive manifest groups. An earlier frozen detector
calibration used 96 legitimate snapshots each from NW02 and NW04
(192 total). That earlier experiment is separate from the CAL01-CAL04
group in the 112-run manifest.

What a snapshot is
------------------
A snapshot is one synchronized set of grid measurements at one simulation
timestamp within one run. In the raw-feature baseline, each snapshot is
represented by 94 selected inputs. The organized CSV for the audited NR01
step-up run has one row per timestamp, with 3,101 saved rows from 0 to 31 s
at 10 ms intervals. That interval was verified for this pilot run. Check
other runs individually. The 96 snapshots per recording refer to samples
selected for the earlier experiment. The archive contains the run
time series, and the exact snapshot selection times were not verified.
