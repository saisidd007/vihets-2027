"""Agent 1 (Monitoring) and episode construction.

Monitoring is deterministic (no LLM): it scans the corrupted stream and raises a
candidate alert for (sensor, time) when any detector fires:
  * robust z-score of the deviation from the normal profile, |z| >= Z_ALERT
  * a reading goes missing (valid -> 0)
  * the same value has been repeated FLAT_ALERT times in a row

Alarms at one sensor are merged into one episode unless: the gap exceeds MERGE_GAP,
a different kind of alarm fires, or a fresh alarm follows a quiet gap after the
episode was already decided.
Each episode is diagnosed DECISION_DELAY steps after the alert (waiting is allowed;
looking ahead is not).

Labelling from the answer log (never visible to any method):
  * an injected fault on this sensor overlaps [alert, decision] -> its label (C1..C5)
  * the original reading at the alert was not clean -> 'EXCLUDED' (DECISIONS D6)
  * otherwise -> 'NOFAULT': C0 and C5 are both correct, action Keep (DECISIONS D13)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .reference import Reference

Z_ALERT = 4.0
FLAT_ALERT = 4
MERGE_GAP = C.STEPS_PER_HOUR
DECISION_DELAY = 6   # 30 min
QUIET_GAP = 3        # steps without alarms that separate two anomalies


def detector_flags(Xc: np.ndarray, ts: pd.DatetimeIndex, ref: Reference, lo: int, hi: int) -> np.ndarray:
    X = Xc[lo:hi]
    t = ts[lo:hi]
    dt = (t.dayofweek >= 5).astype(int)
    slot = ((t.hour * 60 + t.minute) // C.STEP_MINUTES).to_numpy()
    med, sc = ref.med[dt, slot, :], ref.scale[dt, slot, :]
    valid = X > 0
    z = np.where(valid, (X - med) / sc, 0.0)
    f_z = np.abs(z) >= Z_ALERT
    prev = np.vstack([Xc[lo - 1:lo] if lo > 0 else X[:1], X[:-1]])
    f_miss = (~valid) & (prev > 0)
    same = np.vstack([np.zeros((1, X.shape[1]), bool), (X[1:] == X[:-1]) & valid[1:]])
    run = np.zeros(X.shape, dtype=int)
    for k in range(1, X.shape[0]):
        run[k] = np.where(same[k], run[k - 1] + 1, 0)
    f_flat = run == (FLAT_ALERT - 1)
    # bit-coded so episodes can tell detector types apart: 1 = z-score, 2 = missing, 4 = flat
    return f_z * 1 + f_miss * 2 + f_flat * 4


def build_episodes(Xc: np.ndarray, ts: pd.DatetimeIndex, ref: Reference, split: str,
                   lo: int, hi: int) -> pd.DataFrame:
    flags = detector_flags(Xc, ts, ref, lo, hi)
    rows = []
    for i in range(flags.shape[1]):
        last, types, t_dec, current = -10 ** 9, 0, -10 ** 9, None
        for k in np.flatnonzero(flags[:, i]):
            t, ft = lo + int(k), int(flags[k, i])
            new = (t - last > MERGE_GAP                          # long quiet period
                   or (ft & ~types)                               # a different kind of alarm
                   or (t > t_dec and t - last >= QUIET_GAP))      # fresh alarm after a decision
            if new:
                types, t_dec = 0, t + DECISION_DELAY
                current = None
                if t_dec < hi:
                    current = {"split": split, "sensor": i, "t_alert": t, "t_decide": t_dec,
                               "detectors": ft}
                    rows.append(current)
            elif current is not None and t <= current["t_decide"]:
                # only alarms up to the decision time may be recorded (no look-ahead)
                current["detectors"] |= ft
            types |= ft
            last = t
    return pd.DataFrame(rows)


def label_episodes(ep: pd.DataFrame, log: pd.DataFrame, clean: np.ndarray) -> pd.DataFrame:
    ep = ep.copy()
    ep["label"] = "NOFAULT"
    ep["inj_id"] = -1
    by_sensor = {s: g for s, g in log.groupby("sensor")}
    for r in ep.itertuples():
        g = by_sensor.get(r.sensor)
        if g is not None:
            hit = g[(g.start <= r.t_decide) & (g.end > r.t_alert)]
            if len(hit):
                ep.at[r.Index, "label"] = hit.iloc[0].label
                ep.at[r.Index, "inj_id"] = int(hit.iloc[0].inj_id)
                continue
        if not clean[r.t_alert, r.sensor]:
            ep.at[r.Index, "label"] = "EXCLUDED"
    return ep


def detection_report(ep: pd.DataFrame, log: pd.DataFrame) -> pd.DataFrame:
    """Per split and label: how many injected faults raised at least one alert."""
    found = set(ep.loc[ep.inj_id >= 0, "inj_id"])
    log = log.assign(detected=log.inj_id.isin(found))
    return log.groupby(["split", "label"]).detected.agg(["sum", "count", "mean"]).round(3)


# DECISIONS D16: NOFAULT alerts whose ORIGINAL data already shows a spike-like glitch (a jump of
# >= 20 mph lasting 1-2 readings, the signature of an injected spike) cannot be verified either way.
# Like originally broken data (D6) they are excluded from training and scoring, for every method.
SPIKE_LIKE_JUMP_MPH = 20.0


def exclude_original_spikes(ep: pd.DataFrame, feats: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    look = ((feats.label == "NOFAULT") & (feats["spike.max_outlier_dev_mph"] >= SPIKE_LIKE_JUMP_MPH)
            & (feats["spike.max_outlier_run"] <= 2))
    ids = set(feats.loc[look, "episode_id"])
    ep = ep.copy()
    ep.loc[ep.episode_id.isin(ids), "label"] = "EXCLUDED_SPIKE"
    return ep, feats[~look].reset_index(drop=True), len(ids)
