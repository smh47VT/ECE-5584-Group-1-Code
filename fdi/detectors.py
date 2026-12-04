"""Detectors. Each one maps a table of measurements to an anomaly score (higher = more
suspicious). Thresholds are set afterwards on benign calibration data (see `calibrate`).

physics   max normalised physics residual (fdi.physics)            benign data only
iforest   Isolation Forest on the measurement vector               benign data only
pca       PCA model of benign data: max(SPE, Hotelling T^2)         benign data only
ocsvm     One-Class SVM (RBF kernel) on standardised channels       benign data only
lof       Local Outlier Factor (novelty mode) on standardised data  benign data only
dae       dense autoencoder reconstruction error (fdi.neural)       benign data only
gru_ae    GRU sequence autoencoder, 200 ms windows (fdi.neural)     benign data only
gnn_ae    graph autoencoder over the 14 buses (fdi.neural)          benign data only
rf        Random Forest classifier                                  benign + common attacks
hgb       Histogram gradient-boosted trees classifier               benign + common attacks
ocsvm, lof, dae, gru_ae and gnn_ae were first built by Junaid in notebooks (benign-only
false-alarm study) and are ported here so every detector shares data, splits, seed and
thresholds.

layered   alarm if any component alarms (physics OR pca OR hgb by default); each component
          is thresholded at target_fpr / n_components so the union stays near target_fpr
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from .neural import DenseAEDetector, GraphAEDetector, GRUAEDetector
from .physics import PhysicsChecks

BASE_DETECTORS = ["physics", "iforest", "pca", "ocsvm", "lof", "dae", "gru_ae", "gnn_ae", "rf", "hgb"]
ANOMALY_MODELS = ["iforest", "pca", "ocsvm", "lof", "dae", "gru_ae", "gnn_ae"]   # benign-only ML


class PhysicsDetector:
    name = "physics"

    def __init__(self, cfg: dict):
        self.checks = PhysicsChecks()

    def fit(self, benign: pd.DataFrame, meas: list[str], train=None) -> "PhysicsDetector":
        self.checks.fit(benign)
        return self

    def score(self, df: pd.DataFrame, meas: list[str]) -> np.ndarray:
        return self.checks.score(df)


class IsolationForestDetector:
    name = "iforest"

    def __init__(self, cfg: dict):
        p = cfg["detectors"]["isolation_forest"]
        self.model = IsolationForest(n_estimators=p["n_estimators"], max_samples=p["max_samples"],
                                     random_state=cfg["seed"], n_jobs=-1)

    def fit(self, benign, meas, train=None):
        self.model.fit(benign[meas].to_numpy())
        return self

    def score(self, df, meas):
        return -self.model.score_samples(df[meas].to_numpy())


class PCADetector:
    """Classic multivariate statistical process monitoring: the benign data span a
    low-dimensional subspace. SPE (squared prediction error) flags points off that subspace
    (broken correlations, e.g. KCL), T^2 flags points far along it (unusual operating point)."""
    name = "pca"

    def __init__(self, cfg: dict):
        self.var = cfg["detectors"]["pca"]["explained_variance"]

    def fit(self, benign, meas, train=None):
        x = benign[meas].to_numpy()
        self.scaler = StandardScaler().fit(x)
        xs = self.scaler.transform(x)
        self.pca = PCA(n_components=self.var, svd_solver="full").fit(xs)
        spe, t2 = self._stats(xs)
        self.spe_ref, self.t2_ref = np.quantile(spe, 0.999), np.quantile(t2, 0.999)
        return self

    def _stats(self, xs):
        t = self.pca.transform(xs)
        recon = self.pca.inverse_transform(t)
        spe = ((xs - recon) ** 2).sum(axis=1)
        t2 = (t ** 2 / self.pca.explained_variance_).sum(axis=1)
        return spe, t2

    def score(self, df, meas):
        spe, t2 = self._stats(self.scaler.transform(df[meas].to_numpy()))
        return np.maximum(spe / self.spe_ref, t2 / self.t2_ref)


def _subsample(df: pd.DataFrame, k: int, seed: int) -> pd.DataFrame:
    """Random benign rows for models whose cost grows quickly with the training set size."""
    idx = np.random.default_rng(seed).choice(len(df), size=min(k, len(df)), replace=False)
    return df.iloc[np.sort(idx)]


class OneClassSVMDetector:
    name = "ocsvm"

    def __init__(self, cfg: dict):
        self.p, self.seed = cfg["detectors"]["one_class_svm"], cfg["seed"]

    def fit(self, benign, meas, train=None):
        x = _subsample(benign, self.p["max_fit_rows"], self.seed)[meas].to_numpy()
        self.scaler = StandardScaler().fit(x)
        self.model = OneClassSVM(kernel="rbf", gamma=self.p["gamma"], nu=self.p["nu"]).fit(self.scaler.transform(x))
        return self

    def score(self, df, meas):
        return -self.model.score_samples(self.scaler.transform(df[meas].to_numpy()))


class LOFDetector:
    name = "lof"

    def __init__(self, cfg: dict):
        self.p, self.seed = cfg["detectors"]["local_outlier_factor"], cfg["seed"]

    def fit(self, benign, meas, train=None):
        x = _subsample(benign, self.p["max_fit_rows"], self.seed)[meas].to_numpy()
        self.scaler = StandardScaler().fit(x)
        self.model = LocalOutlierFactor(n_neighbors=self.p["n_neighbors"], novelty=True,
                                        n_jobs=-1).fit(self.scaler.transform(x))
        return self

    def score(self, df, meas):
        xs = self.scaler.transform(df[meas].to_numpy())
        return np.concatenate([-self.model.score_samples(b) for b in np.array_split(xs, max(1, len(xs) // 8192))])


class SupervisedDetector:
    def __init__(self, cfg: dict, kind: str):
        self.name = kind
        d = cfg["detectors"]
        if kind == "rf":
            p = d["random_forest"]
            self.model = RandomForestClassifier(n_estimators=p["n_estimators"],
                                                min_samples_leaf=p["min_samples_leaf"],
                                                n_jobs=-1, random_state=cfg["seed"])
        elif kind == "hgb":
            p = d["hist_gbt"]
            self.model = HistGradientBoostingClassifier(max_iter=p["max_iter"],
                                                        learning_rate=p["learning_rate"],
                                                        max_leaf_nodes=p["max_leaf_nodes"],
                                                        random_state=cfg["seed"])
        else:
            raise ValueError(kind)

    def fit(self, benign, meas, train=None):
        self.model.fit(train[meas].to_numpy(), train["label"].to_numpy())
        return self

    def score(self, df, meas):
        if self.name == "rf":
            # parallel prediction sums tree probabilities in arbitrary order -> last-digit
            # differences between runs; predict single-threaded for bit-exact reproducibility
            self.model.set_params(n_jobs=1)
        return self.model.predict_proba(df[meas].to_numpy())[:, 1]


def build(cfg: dict) -> dict:
    return {
        "physics": PhysicsDetector(cfg),
        "iforest": IsolationForestDetector(cfg),
        "pca": PCADetector(cfg),
        "ocsvm": OneClassSVMDetector(cfg),
        "lof": LOFDetector(cfg),
        "dae": DenseAEDetector(cfg),
        "gru_ae": GRUAEDetector(cfg),
        "gnn_ae": GraphAEDetector(cfg),
        "rf": SupervisedDetector(cfg, "rf"),
        "hgb": SupervisedDetector(cfg, "hgb"),
    }


def calibrate(benign_scores: np.ndarray, target_fpr: float) -> float:
    """Threshold so that a fraction `target_fpr` of benign calibration rows alarm."""
    return float(np.quantile(benign_scores, 1.0 - target_fpr, method="higher"))


def layered_combos(components: list[str]) -> list[tuple[str, ...]]:
    """All non-empty subsets of the layered components (for the ablation)."""
    return [c for r in range(1, len(components) + 1) for c in combinations(components, r)]


def combo_name(combo: tuple[str, ...]) -> str:
    return "+".join(combo)


def layered_thresholds(cal_scores: dict, combos, target_fpr: float) -> dict:
    """Per-combo, per-component thresholds at target_fpr / n_components."""
    return {combo_name(c): {m: calibrate(cal_scores[m], target_fpr / len(c)) for m in c} for c in combos}


def layered_score(scores: dict, comp_thr: dict) -> np.ndarray:
    """max_i score_i / threshold_i : alarms (> 1) when any component alarms."""
    return np.max([scores[m] / comp_thr[m] for m in comp_thr], axis=0)
