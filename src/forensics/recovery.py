"""Recovery actions and their verification (DECISIONS D9). All offline and simulated.

Actions: Keep, Flag, Estimate, Ignore (= retain, flag, reconstruct, temporarily exclude).

Estimate (reconstruction) fills the affected time steps with
    expected_i(t) + scale_i(t) * weighted median over trusted neighbours of z_j(t)
i.e. "this sensor's normal value, shifted the way its healthy neighbours are shifted now".
It is a same-time estimate, not a forecast.

Before Estimate is accepted it is back-tested: the same estimator is applied to a healthy
neighbour over the same window, where the true readings are visible, and must be accurate.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .tools import ToolContext, _sensor_health

ACTIONS = ["Keep", "Flag", "Estimate", "Ignore"]
MIN_TRUSTED = 2
BACKTEST_MAX_MAE = 6.0          # mph
MAX_EXCLUDED_NEIGHBOURHOOD = 0.3  # at most 30% of a sensor's neighbourhood ignored at once
SPEED_BOUNDS = (0.5, 90.0)

# Acceptable actions per true label, for SCORING only (DECISIONS D9 table)
ACCEPTABLE = {
    "NOFAULT": {"Keep"}, "C0": {"Keep"},
    "C1": {"Estimate"},
    "C2": {"Ignore", "Estimate"},
    "C3": {"Flag", "Estimate"},
    "C4": {"Estimate"},
    "C5": {"Keep"},
}


def _trusted(ctx: ToolContext, i: int, exclude=(), n: int = 6):
    out = []
    for j in ctx.net.neighbours(i):
        if j in exclude:
            continue
        if _sensor_health(ctx, int(j), n) > 0.5:
            w = max(ctx.net.adj[i, j], ctx.net.adj[j, i])
            out.append((int(j), w))
    return out


def estimate(ctx: ToolContext, i: int, t0: int, t1: int, exclude=(), clip: bool = True) -> tuple[np.ndarray, int]:
    """Estimate sensor i over [t0, t1] (t1 <= now). Returns (values, number of neighbours used).

    clip=False returns the raw estimate so the plausibility rule (rule 3) can actually be checked.
    """
    if t1 > ctx.view.now:
        raise PermissionError("cannot estimate beyond now")
    nb = _trusted(ctx, i, exclude)
    idx = np.arange(t0, t1 + 1)
    exp_i, sc_i = ctx.ref.expected(ctx.view.ts, idx, i)
    if not nb:
        return exp_i.copy(), 0
    Z, W = [], []
    for j, w in nb:
        _, x = ctx.view.window(j, ctx.view.now - t0 + 1)
        x = x[: len(idx)]
        e, s = ctx.ref.expected(ctx.view.ts, idx, j)
        z = np.where(x > 0, (x - e) / s, np.nan)
        Z.append(z)
        W.append(w)
    Z, W = np.array(Z), np.array(W)
    est = np.empty(len(idx))
    for k in range(len(idx)):
        m = np.isfinite(Z[:, k])
        if not m.any():
            est[k] = exp_i[k]
            continue
        z, w = Z[m, k], W[m]
        o = np.argsort(z)
        cw = np.cumsum(w[o])
        est[k] = exp_i[k] + sc_i[k] * z[o][np.searchsorted(cw, cw[-1] / 2)]
    return (np.clip(est, *SPEED_BOUNDS) if clip else est), len(nb)


def backtest(ctx: ToolContext, i: int, t0: int, t1: int) -> dict:
    """Apply the estimator to the most similar healthy neighbour and measure its error."""
    nb = _trusted(ctx, i)
    if not nb:
        return {"ok": False, "reason": "no trusted neighbour to back-test on", "mae": None}
    k = max(nb, key=lambda jw: ctx.ref.resid_corr[i, jw[0]])[0]
    est, used = estimate(ctx, k, t0, t1, exclude=(i,))
    _, x = ctx.view.window(k, ctx.view.now - t0 + 1)
    x = x[: len(est)]
    m = x > 0
    if used < 1 or m.sum() == 0:
        return {"ok": False, "reason": "back-test neighbour has no usable data", "mae": None}
    mae = float(np.mean(np.abs(est[m] - x[m])))
    return {"ok": mae <= BACKTEST_MAX_MAE, "mae": round(mae, 2), "neighbour": k,
            "reason": f"estimator error on healthy neighbour {k}: {mae:.1f} mph"}


@dataclass
class ExclusionRegistry:
    """Tracks which sensors are currently ignored, to cap exclusions per neighbourhood."""
    until: dict = field(default_factory=dict)   # sensor -> time index until which it is ignored

    def active(self, t: int) -> set[int]:
        return {s for s, u in self.until.items() if u >= t}

    def add(self, sensor: int, t_until: int) -> None:
        self.until[sensor] = max(self.until.get(sensor, -1), t_until)


def verify_action(ctx: ToolContext, i: int, label: str, action: str, t0: int, t1: int,
                  registry: ExclusionRegistry | None = None, ignore_steps: int = 36) -> dict:
    """Apply the safety rules. Returns the final action and the checks performed."""
    checks = []
    final = action if action in ACTIONS else "Flag"
    if action not in ACTIONS:
        checks.append(f"unknown action '{action}' -> Flag")

    # Rule 1: never hide a real traffic change
    if label == "C5" and final in ("Estimate", "Ignore"):
        checks.append("rule 1: sensor diagnosed as traffic change must not be estimated or ignored -> Keep")
        final = "Keep"

    est = None
    if final == "Estimate":
        nb = _trusted(ctx, i)
        if len(nb) < MIN_TRUSTED:
            checks.append(f"rule 2: only {len(nb)} trusted neighbours (< {MIN_TRUSTED}) -> Flag")
            final = "Flag"
        else:
            bt = backtest(ctx, i, t0, t1)
            checks.append("rule 2 back-test: " + bt["reason"])
            if not bt["ok"]:
                checks[-1] += " -> Flag"
                final = "Flag"
            else:
                # rule 3 is checked on the RAW estimate (clipping first would hide implausible values)
                est, _ = estimate(ctx, i, t0, t1, clip=False)
                if not (np.all(est >= SPEED_BOUNDS[0]) and np.all(est <= SPEED_BOUNDS[1])):
                    checks.append("rule 3: estimate outside plausible speeds -> Flag")
                    final, est = "Flag", None
                else:
                    checks.append("rule 3: estimate within plausible speeds")

    if final == "Ignore" and registry is not None:
        nb = set(ctx.net.neighbours(i).tolist())
        if nb:
            frac = len(nb & registry.active(ctx.view.now)) / len(nb)
            if frac >= MAX_EXCLUDED_NEIGHBOURHOOD:
                checks.append(f"rule 4: {frac:.0%} of neighbourhood already ignored -> Flag")
                final = "Flag"
        if final == "Ignore":
            registry.add(i, ctx.view.now + ignore_steps)

    return {"proposed": action, "final": final, "checks": checks,
            "estimate": None if est is None else [round(float(v), 1) for v in est],
            "verified": final == action}
