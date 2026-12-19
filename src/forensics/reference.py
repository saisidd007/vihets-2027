"""'What is normal' reference statistics, learned from the TRAINING split only (DECISIONS D12).

Computed from the corrupted training stream (not the clean original), because in
real use the available history would also contain faults. Robust statistics
(median / MAD) keep the injected faults from distorting the reference.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C
from .data import Network, flat_run_lengths

POOL_SLOTS = 2          # pool +-2 five-minute slots (+-10 min) to get enough samples
SCALE_FLOOR = 2.0       # mph; avoids huge z-scores in very calm free-flow periods
MAX_RUN = 48


@dataclass
class Reference:
    med: np.ndarray        # (2, 288, N) median speed  [daytype, slot, sensor]; daytype 0=weekday 1=weekend
    scale: np.ndarray      # (2, 288, N) robust std (1.4826*MAD, floored)
    p_run: np.ndarray      # (MAX_RUN+1, N) fraction of valid readings in a flat run >= L
    resid_corr: np.ndarray # (N, N) correlation of residuals between sensors (train)

    def expected(self, ts: pd.DatetimeIndex, t_idx: np.ndarray, i) -> tuple[np.ndarray, np.ndarray]:
        dt, slot = _calendar(ts)
        return self.med[dt[t_idx], slot[t_idx], i], self.scale[dt[t_idx], slot[t_idx], i]

    def p_flat_run(self, i: int, L: int) -> float:
        return float(self.p_run[min(L, MAX_RUN), i])


_CAL_CACHE: dict = {}


def _calendar(ts: pd.DatetimeIndex):
    """(daytype, slot) arrays for every timestamp, computed once per index."""
    key = (id(ts), len(ts))
    if key not in _CAL_CACHE:
        _CAL_CACHE[key] = (np.asarray((ts.dayofweek >= 5).astype(int)),
                           np.asarray((ts.hour * 60 + ts.minute) // C.STEP_MINUTES))
    return _CAL_CACHE[key]


def _daytype_and_slot(ts: pd.DatetimeIndex):
    return (ts.dayofweek >= 5).astype(int), ((ts.hour * 60 + ts.minute) // C.STEP_MINUTES).to_numpy()


def build_reference(Xc: np.ndarray, ts: pd.DatetimeIndex, net: Network,
                    train: tuple[int, int]) -> Reference:
    a, b = train
    X = Xc[a:b].astype(float).copy()
    valid = X > 0
    X[~valid] = np.nan
    dtype, slot = _daytype_and_slot(ts[a:b])
    N = X.shape[1]
    S = C.STEPS_PER_DAY

    med = np.zeros((2, S, N))
    scale = np.zeros((2, S, N))
    for d in (0, 1):
        rows = np.flatnonzero(dtype == d)
        for s in range(S):
            pool = [(s + k) % S for k in range(-POOL_SLOTS, POOL_SLOTS + 1)]
            sel = rows[np.isin(slot[rows], pool)]
            v = X[sel]
            m = np.nanmedian(v, axis=0)
            mad = np.nanmedian(np.abs(v - m), axis=0)
            med[d, s] = m
            scale[d, s] = np.maximum(1.4826 * mad, SCALE_FLOOR)
    # sensors with no valid data in some slot: fall back to the sensor's overall median
    overall = np.nanmedian(X, axis=0)
    bad = ~np.isfinite(med)
    med[bad] = np.broadcast_to(overall, med.shape)[bad]
    scale[~np.isfinite(scale)] = SCALE_FLOOR

    # flat-run statistics on valid readings
    fr = flat_run_lengths(Xc[a:b])
    p_run = np.zeros((MAX_RUN + 1, N))
    nvalid = np.maximum(valid.sum(0), 1)
    for L in range(MAX_RUN + 1):
        p_run[L] = ((fr >= L) & valid).sum(0) / nvalid

    # residual correlation between sensors
    R = X - med[dtype, slot, :]
    Rz = (R - np.nanmean(R, 0)) / np.nanstd(R, 0)
    Rz = np.nan_to_num(Rz)
    resid_corr = (Rz.T @ Rz) / Rz.shape[0]
    return Reference(med=med, scale=scale, p_run=p_run, resid_corr=resid_corr)
