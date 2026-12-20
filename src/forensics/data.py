"""Loading the speed data (METR-LA or PEMS-BAY, see config.DATASET), the road graph, and the chronological split.

Conventions used everywhere in the project:
  X        : float array (T, N), speeds in mph, column order = graph sensor order
  t        : integer time index into X
  i, j     : integer sensor indices (0..N-1)
  dist[i,j]: road-network distance in metres from sensor i to sensor j
             (traffic can travel i -> j); inf if no recorded path.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C


@dataclass
class Network:
    sensor_ids: list[str]          # graph order
    adj: np.ndarray                # (N, N) Gaussian-kernel weights from DCRNN, directed
    dist: np.ndarray               # (N, N) metres, directed, inf where unknown

    @property
    def n(self) -> int:
        return len(self.sensor_ids)

    def downstream(self, i: int) -> np.ndarray:
        """Sensors j that traffic at i flows towards (adj[i, j] > 0), excluding i."""
        m = self.adj[i] > 0
        m[i] = False
        return np.flatnonzero(m)

    def upstream(self, i: int) -> np.ndarray:
        """Sensors j whose traffic flows towards i (adj[j, i] > 0), excluding i."""
        m = self.adj[:, i] > 0
        m[i] = False
        return np.flatnonzero(m)

    def neighbours(self, i: int) -> np.ndarray:
        return np.union1d(self.upstream(i), self.downstream(i))


@dataclass
class Dataset:
    X: np.ndarray                  # (T, N) raw speeds
    timestamps: pd.DatetimeIndex   # (T,)
    net: Network
    splits: dict[str, tuple[int, int]]   # name -> [start, end) time indices

    @property
    def T(self) -> int:
        return self.X.shape[0]


def _distance_matrix(d: pd.DataFrame, id_to_ind: dict[str, int], n: int) -> np.ndarray:
    dist = np.full((n, n), np.inf)
    np.fill_diagonal(dist, 0.0)
    d = d[d["from"].isin(id_to_ind) & d["to"].isin(id_to_ind)]
    fi = d["from"].map(id_to_ind).to_numpy()
    ti = d["to"].map(id_to_ind).to_numpy()
    dist[fi, ti] = d["cost"].to_numpy(dtype=float)
    return dist


def load_network_bay() -> Network:
    """PEMS-BAY: sensor order = columns of pems-bay.h5 (same order as DCRNN's adj_mx_bay.pkl);
    adjacency rebuilt from the distances with DCRNN's gen_adj_mx rule."""
    cols = pd.read_hdf(C.PEMS_BAY_H5, stop=1).columns
    sensor_ids = [str(c) for c in cols]
    id_to_ind = {s: k for k, s in enumerate(sensor_ids)}
    d = pd.read_csv(C.DISTANCES_BAY_CSV, header=None, names=["from", "to", "cost"],
                    dtype={"from": str, "to": str})
    n = len(sensor_ids)
    # DCRNN gen_adj_mx: distances start at inf (no diagonal zeros) before the kernel
    raw = np.full((n, n), np.inf)
    dd = d[d["from"].isin(id_to_ind) & d["to"].isin(id_to_ind)]
    raw[dd["from"].map(id_to_ind).to_numpy(), dd["to"].map(id_to_ind).to_numpy()] = dd["cost"].to_numpy(float)
    std = raw[~np.isinf(raw)].std()
    adj = np.exp(-np.square(raw / std))
    adj[adj < C.ADJ_KERNEL_THRESHOLD] = 0.0
    return Network(sensor_ids=sensor_ids, adj=adj, dist=_distance_matrix(d, id_to_ind, n))


def load_network() -> Network:
    if C.DATASET == "pems-bay":
        return load_network_bay()
    with open(C.ADJ_PKL, "rb") as f:
        sensor_ids, id_to_ind, adj = pickle.load(f, encoding="latin1")
    sensor_ids = [str(s) for s in sensor_ids]
    id_to_ind = {str(k): v for k, v in id_to_ind.items()}

    d = pd.read_csv(C.DISTANCES_CSV, dtype={"from": str, "to": str})
    n = len(sensor_ids)
    dist = np.full((n, n), np.inf)
    np.fill_diagonal(dist, 0.0)
    d = d[d["from"].isin(id_to_ind) & d["to"].isin(id_to_ind)]
    fi = d["from"].map(id_to_ind).to_numpy()
    ti = d["to"].map(id_to_ind).to_numpy()
    dist[fi, ti] = d["cost"].to_numpy(dtype=float)
    return Network(sensor_ids=sensor_ids, adj=np.asarray(adj, dtype=float), dist=dist)


def chronological_splits(T: int) -> dict[str, tuple[int, int]]:
    f = C.SPLIT_FRACTIONS
    n_train = int(round(T * f["train"]))
    n_val = int(round(T * f["val"]))
    return {
        "train": (0, n_train),
        "val": (n_train, n_train + n_val),
        "test": (n_train + n_val, T),
    }


def load_dataset() -> Dataset:
    net = load_network()
    df = pd.read_hdf(C.PEMS_BAY_H5 if C.DATASET == "pems-bay" else C.METR_LA_H5)
    df.columns = [str(c) for c in df.columns]
    missing = set(net.sensor_ids) - set(df.columns)
    if missing:
        raise ValueError(f"{len(missing)} graph sensors missing from speed data")
    df = df[net.sensor_ids]                       # enforce graph order
    X = df.to_numpy(dtype=float)
    return Dataset(X=X, timestamps=pd.DatetimeIndex(df.index), net=net,
                   splits=chronological_splits(len(df)))


def invalid_mask(X: np.ndarray) -> np.ndarray:
    """True where a reading is missing or physically implausible."""
    return (~np.isfinite(X)) | (X <= C.MISSING_VALUE) | (X > C.MAX_PLAUSIBLE_SPEED)


def flat_run_lengths(X: np.ndarray) -> np.ndarray:
    """For each (t, i): length of the run of identical consecutive values that contains t.

    Used to find segments where the ORIGINAL data already looks frozen.
    """
    T, N = X.shape
    out = np.ones((T, N), dtype=np.int32)
    for i in range(N):
        x = X[:, i]
        change = np.empty(T, dtype=bool)
        change[0] = True
        change[1:] = x[1:] != x[:-1]
        run_id = np.cumsum(change)
        counts = np.bincount(run_id)
        out[:, i] = counts[run_id]
    return out
