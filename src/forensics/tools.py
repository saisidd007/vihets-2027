"""Analytical tools (DECISIONS D8). Plain Python; the LLM never computes numbers itself.

Every tool:
  * reads speeds ONLY through a CausalView, which cannot return data after `now`
    (brief s11.3), and never sees the answer log or the clean original;
  * returns an Evidence object with an id, numeric fields, a one-line summary and a cost.

Tool groups (used for H1: temporal-only vs spatial-only vs both):
  temporal: deviation, spike, flatline, missing, drift
  spatial : neighbour_consensus, propagation
  utility : recent_readings, inspect_neighbour (for the LLM to look at raw numbers)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import config as C
from .data import Network
from .reference import Reference

H = C.STEPS_PER_HOUR


# --------------------------------------------------------------------------- causal access
class CausalView:
    """Read-only, time-locked access to the corrupted stream."""

    def __init__(self, Xc: np.ndarray, ts: pd.DatetimeIndex, now: int):
        self._X = Xc
        self.ts = ts
        self.now = int(now)

    def window(self, i, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Last n readings up to and including `now`. Returns (time indices, values)."""
        a = max(self.now - n + 1, 0)
        idx = np.arange(a, self.now + 1)
        return idx, self._X[a:self.now + 1, i].astype(float)

    def at(self, t: int, i):
        if t > self.now:
            raise PermissionError("future observation requested")
        return float(self._X[t, i]) if np.isscalar(i) else self._X[t, i].astype(float)


@dataclass
class ToolContext:
    view: CausalView
    net: Network
    ref: Reference


@dataclass
class Evidence:
    eid: str
    tool: str
    sensor: int
    now: int
    values: dict
    summary: str
    cost: int = 1
    group: str = "temporal"

    def as_prompt(self) -> str:
        # field names are shown so the agents can cite them in checkable claims
        fields = json.dumps(self.values, separators=(",", ":"))
        return f"[{self.eid}] {self.tool}(sensor={self.sensor}): {self.summary}\n    fields: {fields}"


# --------------------------------------------------------------------------- helpers
def _resid_z(ctx: ToolContext, i: int, n: int):
    """Residual vs. the normal profile, and its robust z-score, over the last n steps."""
    idx, x = ctx.view.window(i, n)
    exp, sc = ctx.ref.expected(ctx.view.ts, idx, i)
    valid = x > 0
    r = np.where(valid, x - exp, np.nan)
    return idx, x, exp, r, r / sc, valid


def _run_len_end(mask: np.ndarray) -> int:
    """Length of the True-run ending at the last element."""
    n = 0
    for v in mask[::-1]:
        if not v:
            break
        n += 1
    return n


def _flat_run_end(x: np.ndarray) -> int:
    """Number of identical consecutive valid readings ending at the last element."""
    if len(x) == 0 or x[-1] <= 0:
        return 0
    n = 1
    for k in range(len(x) - 2, -1, -1):
        if x[k] != x[-1]:
            break
        n += 1
    return n


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def _f(v, nd=2):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def _sensor_health(ctx: ToolContext, j: int, n: int) -> float:
    """1 = trustworthy neighbour, 0 = should not be used as evidence (missing or frozen)."""
    _, x = ctx.view.window(j, n)
    if (x <= 0).mean() > 0.5:
        return 0.0
    if _flat_run_end(x) >= 6:
        return 0.0
    return 1.0 - (x <= 0).mean()


# --------------------------------------------------------------------------- temporal tools
def recent_readings(ctx: ToolContext, i: int, n: int = 12) -> dict:
    idx, x, exp, r, z, valid = _resid_z(ctx, i, n)
    vals = {"readings": [round(v, 1) for v in x], "expected": [round(v, 1) for v in exp],
            "z": [_f(v, 1) for v in z]}
    s = f"last {len(x)} readings (5-min, oldest first) = {vals['readings']}; normal for this time = {vals['expected']}"
    return {"values": vals, "summary": s, "group": "utility"}


def deviation(ctx: ToolContext, i: int) -> dict:
    """Robust z-score of the last hour vs. the normal profile."""
    _, x, _, r, z, valid = _resid_z(ctx, i, H)
    zz = z[valid]
    if zz.size == 0:
        v = {"z_now": None, "z_min_1h": None, "z_max_1h": None, "n_abs_z_gt3_1h": 0,
             "mean_resid_1h": None, "onset_min_ago": None}
        return {"values": v, "summary": "no valid readings in the last hour"}
    big = np.abs(np.nan_to_num(z)) > 3
    onset = (len(z) - 1 - int(np.argmax(big))) * C.STEP_MINUTES if big.any() else None
    v = {"z_now": _f(z[-1]), "z_min_1h": _f(zz.min()), "z_max_1h": _f(zz.max()),
         "n_abs_z_gt3_1h": int(big.sum()), "mean_resid_1h": _f(np.nanmean(r)),
         "onset_min_ago": onset}
    s = (f"z now={v['z_now']}, min/max z (1h)={v['z_min_1h']}/{v['z_max_1h']}, "
         f"{v['n_abs_z_gt3_1h']}/12 readings with |z|>3, mean deviation {v['mean_resid_1h']} mph, "
         f"first |z|>3 {onset} min ago")
    return {"values": v, "summary": s}


def spike(ctx: ToolContext, i: int) -> dict:
    """Hampel test over the last 2 h: are there isolated outliers that came back to normal?"""
    _, x, _, r, z, valid = _resid_z(ctx, i, 2 * H)
    xs = pd.Series(np.where(valid, x, np.nan))
    med = xs.rolling(7, center=True, min_periods=3).median()
    mad = (xs - med).abs().rolling(7, center=True, min_periods=3).median()
    thr = np.maximum(4 * 1.4826 * mad, 8.0)
    out = ((xs - med).abs() > thr).to_numpy() & valid
    # isolated = outlier runs of length <= 2
    runs, cur = [], 0
    for o in out:
        if o:
            cur += 1
        elif cur:
            runs.append(cur); cur = 0
    if cur:
        runs.append(cur)
    max_dev = float(np.nanmax(np.abs((xs - med).to_numpy()[out]))) if out.any() else 0.0
    last3 = z[-3:]
    back = bool(np.all(np.abs(np.nan_to_num(last3, nan=99)) < 2.5))
    v = {"n_outliers_2h": int(out.sum()), "n_outlier_runs": len(runs),
         "max_outlier_run": int(max(runs) if runs else 0), "max_outlier_dev_mph": _f(max_dev),
         "back_to_normal_now": back}
    s = (f"{v['n_outliers_2h']} Hampel outliers in 2h in {len(runs)} run(s), longest run "
         f"{v['max_outlier_run']} readings, largest jump {v['max_outlier_dev_mph']} mph; "
         f"last 3 readings normal: {back}")
    return {"values": v, "summary": s}


def flatline(ctx: ToolContext, i: int) -> dict:
    """Is the sensor repeating the same value? How unusual is that for this sensor?"""
    _, x = ctx.view.window(i, 3 * H)
    run = _flat_run_end(x)
    longest = max((_flat_run_end(x[:k + 1]) for k in range(len(x))), default=0)
    d = np.abs(np.diff(x[x > 0])) if (x > 0).sum() > 1 else np.array([0.0])
    v = {"flat_run_now": run, "flat_run_minutes": run * C.STEP_MINUTES,
         "longest_flat_run_3h": int(longest),
         "p_run_this_long_train": _f(ctx.ref.p_flat_run(i, max(run, 1)), 5),
         "median_abs_change_mph": _f(np.median(d))}
    s = (f"same value repeated {run} times in a row now ({run * C.STEP_MINUTES} min); "
         f"in training, {v['p_run_this_long_train']} of this sensor's readings were in runs this long; "
         f"median change between readings {v['median_abs_change_mph']} mph")
    return {"values": v, "summary": s}


def missing(ctx: ToolContext, i: int) -> dict:
    """Missing readings at this sensor, and whether neighbours / the whole network are also missing."""
    _, x = ctx.view.window(i, H)
    miss = x <= 0
    run = _run_len_end(miss)
    nb = ctx.net.neighbours(i)
    now_all = ctx.view.at(ctx.view.now, slice(None))
    v = {"missing_run_now": run, "missing_minutes": run * C.STEP_MINUTES,
         "n_missing_1h": int(miss.sum()),
         "frac_neighbours_missing_now": _f((now_all[nb] <= 0).mean() if nb.size else np.nan),
         "frac_network_missing_now": _f((now_all <= 0).mean())}
    s = (f"{run} consecutive missing readings now, {v['n_missing_1h']}/12 missing in last hour; "
         f"neighbours missing now: {v['frac_neighbours_missing_now']}, whole network missing: "
         f"{v['frac_network_missing_now']}")
    return {"values": v, "summary": s}


def drift(ctx: ToolContext, i: int) -> dict:
    """Slow, steady change of the deviation over 6 h, compared with neighbours."""
    def slope(j):
        idx, x, _, r, _, valid = _resid_z(ctx, j, 6 * H)
        if valid.sum() < 2 * H:
            return np.nan, np.nan, np.nan
        tt = (idx[valid] - idx[-1]) / H
        rr = r[valid]
        A = np.vstack([tt, np.ones_like(tt)]).T
        coef, res, *_ = np.linalg.lstsq(A, rr, rcond=None)
        pred = A @ coef
        ss = ((rr - rr.mean()) ** 2).sum()
        r2 = 1 - ((rr - pred) ** 2).sum() / ss if ss > 0 else 0.0
        rho = _spearman(tt, rr)
        return coef[0], r2, rho
    sl, r2, rho = slope(i)
    nb = [j for j in ctx.net.neighbours(i) if _sensor_health(ctx, j, 6 * H) > 0.5]
    nb_sl = [slope(j)[0] for j in nb[:8]]
    nb_med = float(np.nanmedian(nb_sl)) if nb_sl and np.isfinite(nb_sl).any() else np.nan
    v = {"slope_mph_per_h": _f(sl), "r2": _f(r2), "spearman": _f(rho),
         "neighbour_median_slope": _f(nb_med),
         "slope_minus_neighbours": _f(sl - nb_med) if np.isfinite(nb_med) else _f(sl)}
    s = (f"6h trend of deviation {v['slope_mph_per_h']} mph/h (R2={v['r2']}, Spearman={v['spearman']}); "
         f"healthy neighbours' median trend {v['neighbour_median_slope']} mph/h")
    return {"values": v, "summary": s}


# --------------------------------------------------------------------------- spatial tools
def neighbour_consensus(ctx: ToolContext, i: int) -> dict:
    """Do trusted neighbours show the same deviation right now (last 30 min)?"""
    n = 6
    _, _, _, _, zi, vi = _resid_z(ctx, i, n)
    zi_med = float(np.nanmedian(zi)) if vi.any() else np.nan
    out = {}
    for name, group in (("up", ctx.net.upstream(i)), ("down", ctx.net.downstream(i))):
        zs, ws = [], []
        for j in group:
            h = _sensor_health(ctx, j, n)
            if h <= 0:
                continue
            _, _, _, _, zj, vj = _resid_z(ctx, j, n)
            if not vj.any():
                continue
            zs.append(float(np.nanmedian(zj)))
            ws.append(h * ctx.net.adj[i, j] if name == "down" else h * ctx.net.adj[j, i])
        zs, ws = np.array(zs), np.array(ws)
        out[name] = (len(group), len(zs), zs, ws)
    allz = np.concatenate([out["up"][2], out["down"][2]])
    allw = np.concatenate([out["up"][3], out["down"][3]])
    n_tot = out["up"][0] + out["down"][0]
    if allz.size:
        order = np.argsort(allz)
        cw = np.cumsum(allw[order])
        wmed = float(allz[order][np.searchsorted(cw, cw[-1] / 2)])
    else:
        wmed = np.nan

    def frac(z, cond):
        return _f(cond(z).mean()) if z.size else None
    v = {"z_sensor_30min": _f(zi_med), "n_neighbours": int(n_tot), "n_trusted": int(allz.size),
         "weighted_median_neighbour_z": _f(wmed),
         "frac_trusted_slow": frac(allz, lambda z: z < -3),
         "frac_trusted_fast": frac(allz, lambda z: z > 3),
         "frac_up_slow": frac(out["up"][2], lambda z: z < -3),
         "frac_down_slow": frac(out["down"][2], lambda z: z < -3),
         "gap_sensor_minus_neighbours": _f(zi_med - wmed) if np.isfinite(wmed) else None}
    s = (f"sensor median z (30 min)={v['z_sensor_30min']}; {v['n_trusted']}/{n_tot} neighbours trusted; "
         f"their weighted median z={v['weighted_median_neighbour_z']}; slow (z<-3): "
         f"upstream {v['frac_up_slow']}, downstream {v['frac_down_slow']}")
    return {"values": v, "summary": s, "group": "spatial"}


def propagation(ctx: ToolContext, i: int) -> dict:
    """Does a slowdown spread the way congestion does (downstream first, then upstream)?

    For each trusted neighbour, find when its speed first dropped (z < -3) in the last 2 h and
    compare with this sensor. Congestion moves AGAINST traffic: downstream neighbours should
    slow down earlier, upstream neighbours later.
    """
    n = 2 * H

    def onset(j):
        _, _, _, _, z, _ = _resid_z(ctx, j, n)
        hit = np.nan_to_num(z, nan=0) < -3
        return int(np.argmax(hit)) if hit.any() else None
    oi = onset(i)
    res = {"up": [], "down": []}
    for name, group in (("up", ctx.net.upstream(i)), ("down", ctx.net.downstream(i))):
        for j in group:
            if _sensor_health(ctx, j, n) <= 0:
                continue
            oj = onset(j)
            if oj is not None:
                res[name].append(oj)
    if oi is None:
        v = {"sensor_slowed": False, "n_up_slowed": len(res["up"]), "n_down_slowed": len(res["down"]),
             "down_lead_min": None, "up_lag_min": None, "frac_consistent": None}
        s = (f"sensor itself shows no drop (z<-3) in 2h; neighbours that dropped: upstream "
             f"{len(res['up'])}, downstream {len(res['down'])}")
        return {"values": v, "summary": s, "group": "spatial"}
    down_lead = [(oi - o) * C.STEP_MINUTES for o in res["down"]]   # >0: downstream slowed first
    up_lag = [(o - oi) * C.STEP_MINUTES for o in res["up"]]         # >0: upstream slowed later
    cons = [d >= 0 for d in down_lead] + [u >= 0 for u in up_lag]
    v = {"sensor_slowed": True, "sensor_drop_min_ago": (n - 1 - oi) * C.STEP_MINUTES,
         "n_up_slowed": len(up_lag), "n_down_slowed": len(down_lead),
         "down_lead_min": _f(np.median(down_lead)) if down_lead else None,
         "up_lag_min": _f(np.median(up_lag)) if up_lag else None,
         "frac_consistent": _f(np.mean(cons)) if cons else None}
    s = (f"sensor dropped {v['sensor_drop_min_ago']} min ago; {len(down_lead)} downstream neighbours dropped "
         f"(median {v['down_lead_min']} min earlier), {len(up_lag)} upstream dropped (median "
         f"{v['up_lag_min']} min later); fraction consistent with congestion spreading backwards: "
         f"{v['frac_consistent']}")
    return {"values": v, "summary": s, "group": "spatial"}


def inspect_neighbour(ctx: ToolContext, i: int, j: int | None = None) -> dict:
    """Look at one neighbour's recent readings (for 2-hop expansion by the agent)."""
    nb = ctx.net.neighbours(i)
    if j is None or j not in nb:
        return {"values": {"neighbours": nb.tolist()},
                "summary": f"neighbours of {i}: {nb.tolist()} (call again with j=<id>)", "group": "spatial"}
    r = recent_readings(ctx, j)
    r["summary"] = f"neighbour {j}: " + r["summary"]
    r["group"] = "spatial"
    return r


# --------------------------------------------------------------------------- registry
TOOLS: dict[str, Callable] = {
    "recent_readings": recent_readings,
    "deviation": deviation,
    "spike": spike,
    "flatline": flatline,
    "missing": missing,
    "drift": drift,
    "neighbour_consensus": neighbour_consensus,
    "propagation": propagation,
    "inspect_neighbour": inspect_neighbour,
}
TEMPORAL_TOOLS = ["deviation", "spike", "flatline", "missing", "drift"]
SPATIAL_TOOLS = ["neighbour_consensus", "propagation"]
FEATURE_TOOLS = TEMPORAL_TOOLS + SPATIAL_TOOLS


class ToolRunner:
    """Calls tools, assigns evidence ids, and logs every call (brief s5.1)."""

    def __init__(self, ctx: ToolContext):
        self.ctx = ctx
        self.ledger: list[Evidence] = []

    def call(self, tool: str, sensor: int, **kw) -> Evidence:
        if tool not in TOOLS:
            raise KeyError(f"unknown tool {tool}")
        out = TOOLS[tool](self.ctx, sensor, **kw)
        ev = Evidence(eid=f"E{len(self.ledger) + 1}", tool=tool, sensor=sensor, now=self.ctx.view.now,
                      values=out["values"], summary=out["summary"], group=out.get("group", "temporal"))
        self.ledger.append(ev)
        return ev

    @property
    def cost(self) -> int:
        return sum(e.cost for e in self.ledger)


def feature_vector(ctx: ToolContext, i: int, tools=FEATURE_TOOLS) -> dict:
    """Run a fixed set of tools and flatten numeric outputs (for baselines and the confidence model)."""
    feats = {}
    for name in tools:
        vals = TOOLS[name](ctx, i)["values"]
        for k, v in vals.items():
            if isinstance(v, bool):
                v = float(v)
            if isinstance(v, (int, float)) or v is None:
                feats[f"{name}.{k}"] = np.nan if v is None else float(v)
    return feats


# --------------------------------------------------------------------------- LangChain wrappers
def langchain_tools(runner: "ToolRunner", sensor: int) -> dict:
    """The analysis tools as LangChain StructuredTools, bound to one episode's runner and sensor.

    Calling one runs the tool through the runner, so it is logged in the evidence ledger and
    counted against the budget. Returns {name: StructuredTool}.
    """
    from langchain_core.tools import StructuredTool

    def make(name):
        def _run() -> str:
            return runner.call(name, sensor).as_prompt()
        doc = (TOOLS[name].__doc__ or name).strip().splitlines()[0]
        return StructuredTool.from_function(_run, name=name, description=doc)
    return {n: make(n) for n in FEATURE_TOOLS}
