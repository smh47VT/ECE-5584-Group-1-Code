"""FDI attack detection on the IEEE 14-bus PSCAD dataset with an AI data center at bus 9.

Modules
-------
config     load config.yaml, resolve paths, seed control
data       read the PSCAD archive, verify it, cache one parquet table
physics    physics consistency checks (KCL, meter identity, branch ends, line losses)
attacks    false data injection catalogue and injection into benign runs
detectors  physics, anomaly (Isolation Forest, PCA), supervised (RF, HistGBT), layered
evaluate   row/event metrics, per-attack breakdowns, tables
figures    all report figures
"""
