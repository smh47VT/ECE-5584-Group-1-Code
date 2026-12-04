"""Neural autoencoder detectors (PyTorch, CPU), ported from Junaid's notebooks 04-06.

All three are trained on benign data only and score a snapshot by its reconstruction
error (mean squared error of the standardised input): data that do not look like benign
operation reconstruct badly.

dae     dense autoencoder on one snapshot (176 -> 128 -> 64 -> 32 -> 16 -> ... -> 176)
gru_ae  GRU sequence autoencoder on the last 20 snapshots (200 ms); the score is the
        reconstruction error of the newest snapshot. This is the only temporal detector.
gnn_ae  graph autoencoder: two graph-convolution layers over the 14 buses (topology read
        from the measurement channel names), 4 features per bus

Differences from the original notebooks (for a consistent comparison with the other
detectors): same 176 measurement channels as every detector (the graph model uses bus-level
aggregates of them), start-up rows (t < 2 s) dropped, seed from config.yaml, deterministic
CPU training, hyper-parameters in config.yaml.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from .physics import INJECTION_METERS, Topology


def seed_torch(seed: int) -> torch.Generator:
    """Seed torch and force deterministic kernels; returns a generator for data shuffling."""
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    return torch.Generator().manual_seed(seed)


def train_autoencoder(model: nn.Module, data: np.ndarray, p: dict, seed: int) -> list[float]:
    """Minimise mean squared reconstruction error with Adam. Returns the loss per epoch."""
    gen = seed_torch(seed)
    x = torch.from_numpy(data.astype(np.float32))
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x), batch_size=p["batch_size"],
                                         shuffle=True, generator=gen)
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"])
    loss_fn = nn.MSELoss()
    losses = []
    model.train()
    for _ in range(p["epochs"]):
        total = 0.0
        for (batch,) in loader:
            opt.zero_grad()
            loss = loss_fn(model(batch), batch)
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        losses.append(total / len(x))
    model.eval()
    return losses


def _subsample(n: int, k: int, seed: int) -> np.ndarray:
    return np.sort(np.random.default_rng(seed).choice(n, size=min(k, n), replace=False))


# ------------------------------------------------------------------- dense autoencoder
class DenseAE(nn.Module):
    def __init__(self, n_in: int, hidden: list[int], latent: int):
        super().__init__()
        sizes = [n_in, *hidden, latent]
        enc, dec = [], []
        for a, b in zip(sizes[:-1], sizes[1:]):
            enc += [nn.Linear(a, b), nn.ReLU()]
        rev = sizes[::-1]
        for a, b in zip(rev[:-1], rev[1:]):
            dec += [nn.Linear(a, b), nn.ReLU()]
        self.net = nn.Sequential(*enc[:-1], *dec[:-1])   # no activation on latent / output

    def forward(self, x):
        return self.net(x)


class DenseAEDetector:
    name = "dae"
    temporal = False

    def __init__(self, cfg: dict):
        self.p, self.seed = cfg["detectors"]["dense_autoencoder"], cfg["seed"]

    def fit(self, benign, meas, train=None):
        x = benign[meas].to_numpy()[_subsample(len(benign), self.p["max_fit_rows"], self.seed)]
        self.scaler = StandardScaler().fit(x)
        seed_torch(self.seed)
        self.model = DenseAE(len(meas), self.p["hidden"], self.p["latent"])
        self.losses = train_autoencoder(self.model, self.scaler.transform(x), self.p, self.seed)
        return self

    def score(self, df, meas):
        x = torch.from_numpy(self.scaler.transform(df[meas].to_numpy()).astype(np.float32))
        with torch.no_grad():
            return np.concatenate([((self.model(b) - b) ** 2).mean(dim=1).numpy() for b in x.split(8192)])


# --------------------------------------------------------------- GRU sequence autoencoder
class GRUAE(nn.Module):
    def __init__(self, n_in: int, hidden: int):
        super().__init__()
        self.encoder = nn.GRU(n_in, hidden, batch_first=True)
        self.decoder = nn.GRU(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_in)

    def forward(self, x):
        _, h = self.encoder(x)
        dec_in = h[-1].unsqueeze(1).expand(-1, x.size(1), -1)
        dec, _ = self.decoder(dec_in, h)
        return self.out(dec)


def _run_keys(df: pd.DataFrame) -> np.ndarray:
    """One key per contiguous run (a benign run, or one attacked copy of it)."""
    copy = df["copy"].astype(str) if "copy" in df.columns else ""
    return (df["case_id"].astype(str) + "|" + copy).to_numpy()


def _windows(values: np.ndarray, keys: np.ndarray, length: int, rows: np.ndarray | None = None) -> np.ndarray:
    """Index windows [row-length+1 .. row] that stay inside one run. Rows near the start of a
    run are padded by repeating the run's first sample (the data start at t = 2.0 s)."""
    starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
    run_start = np.repeat(starts, np.diff(np.r_[starts, len(keys)]))
    rows = np.arange(len(keys)) if rows is None else rows
    offs = np.arange(-length + 1, 1)
    idx = rows[:, None] + offs[None, :]
    return np.maximum(idx, run_start[rows][:, None])


class GRUAEDetector:
    name = "gru_ae"
    temporal = True      # needs full-resolution (10 ms), time-ordered rows of each run

    def __init__(self, cfg: dict):
        self.p, self.seed = cfg["detectors"]["gru_autoencoder"], cfg["seed"]

    def fit(self, benign_full, meas, train=None):
        df = benign_full.sort_values(["case_id", "time_s"]).reset_index(drop=True)
        self.scaler = StandardScaler().fit(df[meas].to_numpy())
        vals = self.scaler.transform(df[meas].to_numpy()).astype(np.float32)
        keys = _run_keys(df)
        rows = _subsample(len(df), self.p["max_fit_windows"], self.seed)
        seqs = vals[_windows(vals, keys, self.p["sequence_length"], rows)]
        seed_torch(self.seed)
        self.model = GRUAE(len(meas), self.p["hidden"])
        self.losses = train_autoencoder(self.model, seqs, self.p, self.seed)
        return self

    def score_at(self, df_full, meas, rows: np.ndarray) -> np.ndarray:
        """Scores for the given rows of a full-resolution table (rows in time order per run)."""
        vals = self.scaler.transform(df_full[meas].to_numpy()).astype(np.float32)
        win = _windows(vals, _run_keys(df_full), self.p["sequence_length"], rows)
        out = []
        with torch.no_grad():
            for b in np.array_split(np.arange(len(win)), max(1, len(win) // 4096)):
                seq = torch.from_numpy(vals[win[b]])
                out.append(((self.model(seq)[:, -1] - seq[:, -1]) ** 2).mean(dim=1).numpy())
        return np.concatenate(out)


# ------------------------------------------------------------------- graph autoencoder
def bus_features(df: pd.DataFrame, topo: Topology) -> np.ndarray:
    """Per-bus features (n, 14, 4): |V|, sum of outgoing P, sum of outgoing Q, metered P
    injection (pu; 0 where the bus has no meter). All are functions of the 176 channels."""
    feats = []
    for b in topo.buses:
        v = df[f"BUS{b:02d}_V_POS_PU"].to_numpy()
        p = df[topo.out_flows[b]].to_numpy().sum(axis=1)
        q = df[[c.replace("P", "Q", 1) for c in topo.out_flows[b]]].to_numpy().sum(axis=1)
        inj = np.zeros(len(df))
        if b in INJECTION_METERS:
            ch, fac = INJECTION_METERS[b]
            inj = fac * df[ch].to_numpy() / 100.0
        feats.append(np.stack([v, p, q, inj], axis=1))
    return np.stack(feats, axis=1)


class GraphAE(nn.Module):
    def __init__(self, adjacency: torch.Tensor, n_feat: int, hidden: list[int], latent: int):
        super().__init__()
        self.register_buffer("adj", adjacency)
        n_bus = adjacency.shape[0]
        self.gc1, self.gc2 = nn.Linear(n_feat, hidden[0]), nn.Linear(hidden[0], hidden[1])
        self.enc = nn.Linear(n_bus * hidden[1], latent)
        self.dec = nn.Sequential(nn.Linear(latent, 128), nn.ReLU(), nn.Linear(128, n_bus * n_feat))
        self.shape = (n_bus, n_feat)

    def forward(self, x):
        h = torch.relu(self.gc1(self.adj @ x))
        h = torch.relu(self.gc2(self.adj @ h))
        return self.dec(self.enc(h.flatten(1))).reshape(-1, *self.shape)


class GraphAEDetector:
    name = "gnn_ae"
    temporal = False

    def __init__(self, cfg: dict):
        self.p, self.seed = cfg["detectors"]["graph_autoencoder"], cfg["seed"]

    def _scaled(self, df):
        f = bus_features(df, self.topo)
        return ((f - self.mu) / self.sd).astype(np.float32)

    def fit(self, benign, meas, train=None):
        self.topo = Topology.from_columns(meas)
        sub = benign.iloc[_subsample(len(benign), self.p["max_fit_rows"], self.seed)]
        f = bus_features(sub, self.topo)
        self.mu, self.sd = f.mean(axis=0), f.std(axis=0)
        self.sd[self.sd < 1e-12] = 1.0
        n = len(self.topo.buses)
        a = np.eye(n, dtype=np.float32)
        pos = {b: k for k, b in enumerate(self.topo.buses)}
        for i, j in self.topo.lines:
            a[pos[i], pos[j]] = a[pos[j], pos[i]] = 1.0
        d = a.sum(axis=1) ** -0.5
        seed_torch(self.seed)
        self.model = GraphAE(torch.from_numpy(d[:, None] * a * d[None, :]), f.shape[2],
                             self.p["hidden"], self.p["latent"])
        self.losses = train_autoencoder(self.model, self._scaled(sub), self.p, self.seed)
        return self

    def score(self, df, meas):
        x = torch.from_numpy(self._scaled(df))
        with torch.no_grad():
            return np.concatenate([((self.model(b) - b) ** 2).mean(dim=(1, 2)).numpy() for b in x.split(8192)])
