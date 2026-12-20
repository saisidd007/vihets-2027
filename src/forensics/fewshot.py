"""Few-shot examples for the adjudicator, built from TRAINING episodes only (DECISIONS D12).

For each class we take one training episode that the confidence model finds clear-cut,
run the tools that matter most for that class, and write a worked decision with claims
generated from the actual tool outputs (so every example claim is true).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .confidence import CLASSES, ConfidenceModel, to_class
from .tools import CausalView, ToolContext, ToolRunner

KEY_TOOLS = {
    "C0": ["deviation", "neighbour_consensus"],
    "C1": ["spike", "neighbour_consensus"],
    "C2": ["flatline", "neighbour_consensus"],
    "C3": ["drift", "deviation", "flatline"],
    "C4": ["missing", "neighbour_consensus"],
    "C5": ["deviation", "neighbour_consensus"],
    "C0~C1": ["spike", "deviation"],
    "C0~C5": ["deviation", "neighbour_consensus"],
}
# (tool, field, op) pairs used to write example claims; the value is taken from the real output
KEY_CLAIMS = {
    "C0": [("deviation", "n_abs_z_gt3_1h", "<="), ("neighbour_consensus", "frac_trusted_slow", "<=")],
    "C1": [("spike", "max_outlier_dev_mph", ">="), ("spike", "max_outlier_run", "<=")],
    "C2": [("flatline", "longest_flat_run_3h", ">="), ("flatline", "p_run_this_long_train", "<=")],
    "C3": [("drift", "spearman", "approx"), ("deviation", "mean_resid_1h", "approx"),
           ("flatline", "longest_flat_run_3h", "<=")],
    "C4": [("missing", "n_missing_1h", ">="), ("missing", "frac_network_missing_now", "<=")],
    "C5": [("neighbour_consensus", "frac_trusted_slow", ">="), ("deviation", "n_abs_z_gt3_1h", ">=")],
    "C0~C1": [("spike", "max_outlier_dev_mph", "<="), ("deviation", "n_abs_z_gt3_1h", "<=")],
    "C0~C5": [("neighbour_consensus", "frac_trusted_slow", "<="), ("deviation", "n_abs_z_gt3_1h", "<=")],
}
RATIONALE = {
    "C0": "Only a brief deviation and neighbours are not slow: normal variation.",
    "C1": "One or two readings jump by more than 20 mph, an isolated spike not seen at neighbours.",
    "C2": "The same value repeats far longer than this sensor ever does normally.",
    "C3": "A sustained offset that changes steadily over hours, with no repeated values and neighbours not slow.",
    "C4": "This sensor had missing readings while the rest of the network was reporting.",
    "C5": "A sustained slowdown at this sensor that many trusted neighbours share: real traffic.",
    "C0~C1": "There is an outlier, but the jump is well below 20 mph and brief: normal variation, not a spike.",
    "C0~C5": "The sensor dipped briefly and few neighbours are slow: normal variation, not a traffic change.",
}
TITLE = {"C0~C1": "Look-alike: C0, not a spike", "C0~C5": "Look-alike: C0, not a traffic change"}

# which past cases make a clean, typical illustration of each explanation (feature column filters)
F = {
    "dev": "deviation.n_abs_z_gt3_1h", "slow": "neighbour_consensus.frac_trusted_slow",
    "jump": "spike.max_outlier_dev_mph", "run": "spike.max_outlier_run", "flat": "flatline.longest_flat_run_3h",
    "prun": "flatline.p_run_this_long_train", "rho": "drift.spearman", "miss": "missing.n_missing_1h",
    "net": "missing.frac_network_missing_now", "z30": "neighbour_consensus.z_sensor_30min",
}


def _filter(d: pd.DataFrame, kind: str) -> pd.DataFrame:
    g = lambda k: d[F[k]]  # noqa: E731
    slow = g("slow").fillna(0)
    if kind == "C0":
        return d[(d.label == "NOFAULT") & (g("dev") <= 2) & (g("slow") < 0.1) & (g("jump") < 15)
                 & (d["neighbour_consensus.n_trusted"] >= 3) & (d["deviation.mean_resid_1h"].abs() < 5)
                 & d["deviation.z_now"].notna()]
    if kind == "C1":
        return d[(g("jump") >= 20) & (g("run") <= 2) & (slow <= 0.05)]
    if kind == "C2":
        return d[(g("flat") >= 4) & (g("prun") < 0.05) & (slow <= 0.05)]
    if kind == "C3":
        return d[(g("rho").abs() >= 0.5) & (g("flat") <= 2) & (g("dev") >= 4) & (slow <= 0.05)]
    if kind == "C4":
        return d[(g("miss") >= 1) & (g("net") < 0.2) & (slow <= 0.05)]
    if kind == "C5":
        return d[(d.label == "C5") & (slow >= 0.25) & (g("dev") >= 6)]
    if kind == "C0~C1":
        return d[(d.label == "NOFAULT") & g("jump").between(8, 15) & (g("dev") <= 2)]
    if kind == "C0~C5":
        return d[(d.label == "NOFAULT") & slow.between(0.05, 0.15) & (g("dev") <= 3) & (g("z30") > -3)]
    raise ValueError(kind)


def _typical(cand: pd.DataFrame, kind: str) -> pd.Series:
    """The candidate closest to the median of its group on the fields its claims use (not an extreme case)."""
    cols = [f"{t}.{f}" for t, f, _ in KEY_CLAIMS[kind] if f"{t}.{f}" in cand]
    v = cand[cols].astype(float).abs()
    z = ((v - v.median()) / (v.std() + 1e-9)).abs().sum(1)
    return cand.loc[z.idxmin()]


def build_fewshot(Xc, ds, ref, feats: pd.DataFrame, conf: ConfidenceModel, seed: int = 0) -> str:
    tr = feats[feats.split == "train"].copy()
    p = conf.predict_proba(tr)
    tr["cls"] = tr.label.map(to_class)
    tr["p_true"] = p[np.arange(len(tr)), [CLASSES.index(c) for c in tr.cls]]
    blocks = []
    for kind in list(CLASSES) + ["C0~C1", "C0~C5"]:
        cls = kind.split("~")[0]
        cand = _filter(tr[(tr.cls == cls) & (tr.p_true >= 0.9)], kind)
        if cand.empty:
            continue
        r = _typical(cand, kind)
        ctx = ToolContext(CausalView(Xc, ds.timestamps, int(r.t_decide)), ds.net, ref)
        runner = ToolRunner(ctx)
        for t in KEY_TOOLS[kind]:
            runner.call(t, int(r.sensor))
        by_tool = {e.tool: e for e in runner.ledger}
        claims = []
        for tool, fld, op in KEY_CLAIMS[kind]:
            v = by_tool[tool].values.get(fld)
            if v is None:
                continue
            claims.append({"evidence": by_tool[tool].eid, "field": fld, "op": op, "value": v})
        decision = {"action": "decide", "label": cls, "claims": claims, "rationale": RATIONALE[kind]}
        ev = "\n".join(f"[{e.eid}] {e.tool}: " + json.dumps(e.values, separators=(",", ":"))
                        for e in runner.ledger)
        blocks.append(f"Example ({TITLE.get(kind, cls)}):\n{ev}\nDecision: {json.dumps(decision)}")
    return "\nWorked examples from past cases:\n" + "\n\n".join(blocks) + "\n"
