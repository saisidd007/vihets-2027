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
    "C3": ["drift", "deviation"],
    "C4": ["missing", "neighbour_consensus"],
    "C5": ["neighbour_consensus", "propagation"],
}
# (tool, field, op) pairs used to write example claims; the value is taken from the real output
KEY_CLAIMS = {
    "C0": [("deviation", "n_abs_z_gt3_1h", "<=")],
    "C1": [("spike", "max_outlier_run", "<="), ("spike", "back_to_normal_now", "==")],
    "C2": [("flatline", "flat_run_now", ">="), ("neighbour_consensus", "frac_trusted_slow", "<=")],
    "C3": [("drift", "slope_mph_per_h", "approx"), ("drift", "neighbour_median_slope", "approx")],
    "C4": [("missing", "n_missing_1h", ">="), ("missing", "frac_network_missing_now", "<=")],
    "C5": [("neighbour_consensus", "frac_trusted_slow", ">="), ("propagation", "frac_consistent", ">=")],
}
RATIONALE = {
    "C0": "The deviation is small and short and neighbours behave normally.",
    "C1": "A short isolated jump that has already returned to normal, not seen at neighbours.",
    "C2": "The same value repeats for a long time, unusual for this sensor, while neighbours are normal.",
    "C3": "The deviation grows steadily over hours while neighbours show no similar trend.",
    "C4": "This sensor reports no data while the rest of the network does.",
    "C5": "Neighbours slow down too, and the slowdown spreads in the direction congestion travels.",
}


def build_fewshot(Xc, ds, ref, feats: pd.DataFrame, conf: ConfidenceModel, seed: int = 0) -> str:
    tr = feats[feats.split == "train"].copy()
    p = conf.predict_proba(tr)
    tr["cls"] = tr.label.map(to_class)
    tr["p_true"] = p[np.arange(len(tr)), [CLASSES.index(c) for c in tr.cls]]
    blocks = []
    for cls in CLASSES:
        cand = tr[(tr.cls == cls) & (tr.p_true >= 0.9)]
        if cls == "C5":
            cand = cand[cand.label == "C5"]
        elif cls in ("C1", "C2", "C3", "C4"):
            # a clean illustration: the sensor-fault examples have neighbours that are not slowing down
            cand = cand[cand["neighbour_consensus.frac_trusted_slow"].fillna(0) <= 0.05]
        if cand.empty:
            continue
        r = cand.sample(1, random_state=seed).iloc[0]
        ctx = ToolContext(CausalView(Xc, ds.timestamps, int(r.t_decide)), ds.net, ref)
        runner = ToolRunner(ctx)
        for t in KEY_TOOLS[cls]:
            runner.call(t, int(r.sensor))
        by_tool = {e.tool: e for e in runner.ledger}
        claims = []
        for tool, fld, op in KEY_CLAIMS[cls]:
            v = by_tool[tool].values.get(fld)
            if v is None:
                continue
            claims.append({"evidence": by_tool[tool].eid, "field": fld, "op": op, "value": v})
        decision = {"action": "decide", "label": cls, "claims": claims, "rationale": RATIONALE[cls]}
        ev = "\n".join(f"[{e.eid}] {e.tool}: " + json.dumps(e.values, separators=(",", ":"))
                        for e in runner.ledger)
        blocks.append(f"Example ({cls}):\n{ev}\nDecision: {json.dumps(decision)}")
    return "\nWorked examples from past cases:\n" + "\n\n".join(blocks) + "\n"
