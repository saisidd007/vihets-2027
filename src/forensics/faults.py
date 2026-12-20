"""Controlled fault injection and the answer log (DECISIONS D1, D2, D6, D7).

Faults are written into a COPY of the speed matrix. The original matrix is kept
as the clean reference. Every injection is recorded in the answer log, which no
diagnostic method may read.

Labels: C1 spike, C2 stuck, C3 drift, C4 dropout, C5 network-consistent change
(simulated jam). Noise is deliberately not generated (DECISIONS D3).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from . import config as C
from .data import Network, invalid_mask, flat_run_lengths

LABELS = {"spike": "C1", "stuck": "C2", "drift": "C3", "dropout": "C4", "jam": "C5"}

# Injected values are kept inside the range seen in the real data, so that
# "value outside the normal range" can never give a fake fault away.
SPEED_FLOOR = 3.0
SPEED_CEIL = 70.0


@dataclass
class FaultParams:
    """Severity ranges for the 'seen' benchmark. Robustness sets override these."""
    spike_len: tuple[int, int] = (1, 2)            # steps
    spike_delta: tuple[float, float] = (20, 45)    # mph, |change|
    stuck_len: tuple[int, int] = (12, 36)          # 1-3 h
    drift_len: tuple[int, int] = (36, 96)          # 3-8 h
    drift_delta: tuple[float, float] = (10, 25)    # mph bias reached at the end
    dropout_len: tuple[int, int] = (3, 36)         # 15 min - 3 h
    jam_plateau: tuple[int, int] = (6, 24)         # 30 min - 2 h at full depth
    jam_ramp_in: tuple[int, int] = (2, 4)
    jam_ramp_out: tuple[int, int] = (3, 6)
    jam_drop: tuple[float, float] = (0.4, 0.7)     # fractional speed drop at the seed sensor
    jam_wave_kmh: tuple[float, float] = (15, 20)   # backward shockwave speed
    jam_decay_m: tuple[float, float] = (3000, 6000)  # attenuation length scale
    jam_radius_m: float = 4000.0                   # max upstream distance affected
    jam_min_drop: float = 0.15                     # below this a sensor is not counted as affected
    jam_min_affected: int = 2                      # incl. seed; otherwise not "network-consistent"


@dataclass
class Counts:
    spike: int
    stuck: int
    drift: int
    dropout: int
    jam_events: int


DEFAULT_COUNTS = {
    "train": Counts(400, 400, 400, 400, 150),
    "val": Counts(80, 80, 80, 80, 30),
    "test": Counts(150, 150, 150, 150, 60),
}

LOOKBACK = C.STEPS_PER_HOUR * 3   # history that must be clean before a fault (tools look back)
GUARD = C.STEPS_PER_HOUR          # clean margin after a fault


@dataclass
class Injection:
    inj_id: int
    split: str
    kind: str
    label: str
    sensor: int
    start: int          # inclusive
    end: int            # exclusive
    event_id: int = -1  # shared by all sensors of one jam
    params: dict = field(default_factory=dict)


def clean_mask(X: np.ndarray, max_flat_run: int = 6) -> np.ndarray:
    """True where the ORIGINAL reading can be trusted as clean (DECISIONS D6).

    Excluded: missing/implausible values, and values inside an already-frozen
    run of >= max_flat_run identical readings (30 min by default).
    """
    inv = invalid_mask(X)
    fr = flat_run_lengths(X)
    return ~inv & ~((fr >= max_flat_run) & ~inv)


class _Reserver:
    """Keeps injections apart so each fault has clean history and clean neighbours."""

    def __init__(self, clean: np.ndarray, net: Network):
        self.clean = clean
        self.busy = np.zeros_like(clean, dtype=bool)
        self.net = net
        # prefix sums of "unusable" for O(1) window checks
        self._bad = np.vstack([np.zeros((1, clean.shape[1]), int), np.cumsum(~clean, axis=0)])

    def _window_clean(self, i: int, a: int, b: int) -> bool:
        a, b = max(a, 0), min(b, self.clean.shape[0])
        return self._bad[b, i] - self._bad[a, i] == 0 and not self.busy[a:b, i].any()

    def ok(self, sensors, start: int, end: int, lo: int, hi: int) -> bool:
        a, b = start - LOOKBACK, end + GUARD
        if a < lo or b > hi:
            return False
        if not all(self._window_clean(i, a, b) for i in sensors):
            return False
        ring = set()
        for i in sensors:
            ring.update(self.net.neighbours(i).tolist())
        ring -= set(sensors)
        # neighbours only need to be free of OTHER injections (they may have natural gaps)
        return not any(self.busy[max(a, 0):b, j].any() for j in ring)

    def take(self, sensors, start: int, end: int) -> None:
        a, b = max(start - LOOKBACK, 0), end + GUARD
        for i in sensors:
            self.busy[a:b, i] = True
            for j in self.net.neighbours(i):
                self.busy[a:b, j] = True


def _ri(rng, lo_hi):
    return int(rng.integers(lo_hi[0], lo_hi[1] + 1))


def _ru(rng, lo_hi):
    return float(rng.uniform(lo_hi[0], lo_hi[1]))


def _jam_profile(n_in: int, n_plateau: int, n_out: int) -> np.ndarray:
    ramp_in = np.linspace(0, 1, n_in + 1)[1:]
    ramp_out = np.linspace(1, 0, n_out + 1)[1:]
    return np.concatenate([ramp_in, np.ones(n_plateau), ramp_out])


def inject_split(X: np.ndarray, Xc: np.ndarray, clean: np.ndarray, net: Network,
                 split: str, lo: int, hi: int, counts: Counts, params: FaultParams,
                 rng: np.random.Generator, reserver: _Reserver, next_id: int,
                 max_tries: int = 200_000) -> list[Injection]:
    """Inject faults into Xc[lo:hi] in place. Returns the answer-log entries."""
    log: list[Injection] = []
    N = X.shape[1]
    todo = (["jam"] * counts.jam_events + ["spike"] * counts.spike + ["stuck"] * counts.stuck
            + ["drift"] * counts.drift + ["dropout"] * counts.dropout)
    # jams first: they need the most room
    event_id = 0
    tries = 0
    for kind in todo:
        placed = False
        while not placed and tries < max_tries:
            tries += 1
            i = int(rng.integers(N))
            if kind == "jam":
                placed = _try_jam(X, Xc, net, split, lo, hi, params, rng, reserver, i, log,
                                  next_id + len(log), event_id)
                if placed:
                    event_id += 1
                continue
            if kind == "spike":
                L = _ri(rng, params.spike_len)
            elif kind == "stuck":
                L = _ri(rng, params.stuck_len)
            elif kind == "drift":
                L = _ri(rng, params.drift_len)
            else:
                L = _ri(rng, params.dropout_len)
            s = int(rng.integers(lo + LOOKBACK, hi - L - GUARD))
            if not reserver.ok([i], s, s + L, lo, hi):
                continue
            p = _apply_sensor_fault(kind, X, Xc, i, s, L, params, rng)
            reserver.take([i], s, s + L)
            log.append(Injection(next_id + len(log), split, kind, LABELS[kind], i, s, s + L, -1, p))
            placed = True
        if not placed:
            raise RuntimeError(f"could not place {kind} in {split} after {tries} tries; "
                               "reduce counts")
    return log


def _apply_sensor_fault(kind, X, Xc, i, s, L, params, rng) -> dict:
    seg = X[s:s + L, i]
    if kind == "spike":
        delta = _ru(rng, params.spike_delta)
        # go down if there is room, otherwise up; always stay in the observed range
        down = seg.mean() - delta >= SPEED_FLOOR
        if not down and seg.mean() + delta > SPEED_CEIL:
            down = True
            delta = seg.mean() - SPEED_FLOOR
        sign = -1.0 if down else 1.0
        Xc[s:s + L, i] = np.clip(seg + sign * delta, SPEED_FLOOR, SPEED_CEIL)
        return {"delta_mph": round(sign * delta, 2)}
    if kind == "stuck":
        v = X[s - 1, i]                   # a frozen sensor repeats its last good reading
        Xc[s:s + L, i] = v
        return {"value": round(float(v), 3)}
    if kind == "drift":
        delta = _ru(rng, params.drift_delta) * (1 if rng.random() < 0.5 else -1)
        ramp = np.arange(1, L + 1) / L
        # an upward drift on a free-flowing sensor would be cut off by the 70 mph cap and turn into a
        # flat run at 70 (indistinguishable from a stuck sensor): drift downward in that case
        if delta > 0 and np.mean(seg + delta * ramp > SPEED_CEIL) > 0.05:
            delta = -delta
        bias = delta * ramp
        Xc[s:s + L, i] = np.clip(seg + bias, SPEED_FLOOR, SPEED_CEIL)
        return {"final_bias_mph": round(delta, 2)}
    if kind == "dropout":
        Xc[s:s + L, i] = C.MISSING_VALUE    # dataset convention for a missing reading
        return {}
    raise ValueError(kind)


def _try_jam(X, Xc, net, split, lo, hi, params, rng, reserver, seed, log, first_id, event_id) -> bool:
    n_in, n_pl, n_out = (_ri(rng, params.jam_ramp_in), _ri(rng, params.jam_plateau),
                         _ri(rng, params.jam_ramp_out))
    prof = _jam_profile(n_in, n_pl, n_out)
    drop0 = _ru(rng, params.jam_drop)
    wave_mps = _ru(rng, params.jam_wave_kmh) / 3.6
    decay = _ru(rng, params.jam_decay_m)

    # who is affected: the seed plus upstream sensors within the radius
    d_up = net.dist[:, seed]                       # distance from j to the seed (j upstream)
    cand = np.flatnonzero(np.isfinite(d_up) & (d_up <= params.jam_radius_m))
    members = []
    for j in cand:
        dj = 0.0 if j == seed else float(d_up[j])
        drop = drop0 * np.exp(-dj / decay)
        if drop < params.jam_min_drop:
            continue
        delay = int(round(dj / (wave_mps * C.STEP_MINUTES * 60)))
        members.append((int(j), dj, drop, delay))
    if len(members) < params.jam_min_affected:
        return False

    max_delay = max(m[3] for m in members)
    total = len(prof) + max_delay
    s = int(rng.integers(lo + LOOKBACK, hi - total - GUARD))
    sensors = [m[0] for m in members]
    if not reserver.ok(sensors, s, s + total, lo, hi):
        return False

    for k, (j, dj, drop, delay) in enumerate(members):
        a = s + delay
        b = a + len(prof)
        Xc[a:b, j] = np.clip(X[a:b, j] * (1 - drop * prof), SPEED_FLOOR, SPEED_CEIL)
        log.append(Injection(first_id + k, split, "jam", "C5", j, a, b, event_id,
                             {"seed": int(seed), "dist_to_seed_m": round(dj, 1),
                              "drop": round(drop, 3), "delay_steps": delay}))
    reserver.take(sensors, s, s + total)
    return True


def build_benchmark(X: np.ndarray, net: Network, splits: dict, seed: int,
                    counts: dict | None = None, params: FaultParams | None = None):
    """Return (Xc, answer_log DataFrame, clean mask). X itself is never modified."""
    counts = counts or DEFAULT_COUNTS
    params = params or FaultParams()
    Xc = X.copy()
    clean = clean_mask(X)
    reserver = _Reserver(clean, net)
    log: list[Injection] = []
    for k, name in enumerate(["train", "val", "test"]):
        lo, hi = splits[name]
        rng = np.random.default_rng([seed, k])
        log += inject_split(X, Xc, clean, net, name, lo, hi, counts[name], params,
                            rng, reserver, next_id=len(log))
    df = pd.DataFrame([asdict(e) for e in log])
    return Xc, df, clean
