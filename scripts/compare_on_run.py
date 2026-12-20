"""Score the non-LLM baselines on exactly the cases of an agent run, side by side with the agent.

Usage:  python scripts/compare_on_run.py outputs/runs/val_adaptive_direct_b4_s0_n5_p2.jsonl [--seed 0]

Baselines are trained on the train split only (thresholds chosen on val, as in run_baselines.py).
"I don't know" (C6) = abstain: it counts against coverage, not against accuracy.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics import config as C  # noqa: E402
from forensics import baselines as B  # noqa: E402
from forensics.agents import FIXED_ORDER  # noqa: E402
from forensics.confidence import CLASSES  # noqa: E402


def score(name, labels, pred, extra=""):
    pred = np.asarray(pred, dtype=object)
    ans = pred != "C6"
    ok = B.is_correct(labels[ans], pred[ans]) if ans.any() else np.array([])
    return {"method": name, "n": len(pred), "answered": int(ans.sum()),
            "coverage": round(ans.mean(), 3),
            "correct_when_answered": f"{int(ok.sum())}/{int(ans.sum())}",
            "selective_acc": round(ok.mean(), 3) if ans.any() else np.nan,
            "wrong": int(ans.sum() - ok.sum()), "tools_per_case": extra}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    runs = pd.DataFrame([json.loads(l) for l in args.run.read_text().splitlines() if l.strip()])
    feats = pd.read_csv(C.DATA_PROCESSED / f"seed{args.seed}" / "features.csv.gz")
    tr, va = B.split(feats, "train"), B.split(feats, "val")
    cases = feats.set_index("episode_id").loc[runs.episode_id].reset_index()
    labels = cases.label.to_numpy()
    rows, preds = [], {"true": labels}

    agent_pred = runs.set_index("episode_id").loc[cases.episode_id, "pred"].to_numpy()
    n_tools = runs.tools_used.map(len).mean()
    rows.append(score("OUR AGENT (adaptive, LLM)", labels, agent_pred, f"{n_tools:.1f}"))
    preds["agent"] = agent_pred

    rules = B.tune_rules(tr)
    p = B.rule_cascade(cases, rules)
    rows.append(score("rule cascade (all 7 tools)", labels, p, "7")); preds["rules"] = p

    for kind, label, tools in [("xgboost", "XGBoost, all 7 tools", FIXED_ORDER),
                               ("xgboost", "XGBoost, fixed first 4 tools", FIXED_ORDER[:4]),
                               ("random_forest", "Random Forest, all 7 tools", FIXED_ORDER)]:
        tr_k, va_k, ca_k = (B.mask_to_tools(x, tools) for x in (tr, va, cases))
        f = B.fit_classifier(kind, tr_k, B.feature_cols(feats, tools), seed=args.seed)
        P, Pv = f(ca_k), f(va_k)
        thr = B.choose_threshold(va.label, Pv)
        p_all = B.proba_to_pred(P)
        rows.append(score(label + " (always answers)", labels, p_all, str(len(tools))))
        p_gate = np.where(P.max(1) >= thr, p_all, "C6")
        rows.append(score(label + f" (+ 'I don't know' below {thr:.2f})", labels, p_gate, str(len(tools))))
        preds[label] = p_gate

    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(f"{len(cases)} cases from {args.run.name}\n")
    print(out.to_string(index=False))
    print("\nper-case predictions (C6 = I don't know):")
    print(pd.DataFrame(preds, index=cases.episode_id).to_string())
    dest = C.OUTPUTS / "baselines" / f"compare_{args.run.stem}.csv"
    out.to_csv(dest, index=False)
    print(f"\nsaved {dest}")


if __name__ == "__main__":
    main()
