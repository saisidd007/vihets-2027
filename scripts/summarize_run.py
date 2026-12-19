"""Score agent runs against the answer log (scoring only; agents never see it).

Usage:  python scripts/summarize_run.py outputs/runs/val_adaptive_direct_b4_s0_n5_p2.jsonl [more files]

Rules:
  * C6 = abstention: not right or wrong (DECISIONS D4); reported as coverage.
  * NOFAULT episodes: C0 and C5 both count as correct, correct action Keep (DECISIONS D13).
  * Action correctness uses recovery.ACCEPTABLE.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics import config as C  # noqa: E402
from forensics.recovery import ACCEPTABLE  # noqa: E402


def correct(true, pred):
    if pred == "C6":
        return None
    if true == "NOFAULT":
        return pred in ("C0", "C5")
    return pred == true


def summarize(path: Path, seed: int = 0, show_cases: bool = True) -> dict:
    ep = pd.read_csv(C.DATA_PROCESSED / f"seed{seed}" / "episodes.csv").set_index("episode_id")
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    df["true"] = df.episode_id.map(ep.label)
    df["ok"] = [correct(t, p) for t, p in zip(df.true, df.pred)]
    df["llm_ok"] = [correct(t, p) if p in ("C0", "C1", "C2", "C3", "C4", "C5") else False
                    for t, p in zip(df.true, df.llm_label.fillna("none"))]
    df["action_ok"] = [a in ACCEPTABLE.get(t, set()) for t, a in zip(df.true, df.action_final)]
    ans = df[df.pred != "C6"]
    out = {
        "file": path.name, "n": len(df),
        "coverage": round(len(ans) / len(df), 3),
        "selective_acc": round(ans.ok.mean(), 3) if len(ans) else None,
        "llm_label_acc": round(df.llm_ok.mean(), 3),
        "action_acc": round(df.action_ok.mean(), 3),
        "claims_failed_rate": round(df.n_claims_failed.sum() / max(df.n_claims.sum(), 1), 3),
        "mean_tools": round(df.n_tools.mean(), 2), "mean_llm_calls": round(df.n_llm_calls.mean(), 2),
    }
    if show_cases:
        cols = ["episode_id", "true", "llm_label", "pred", "ok", "tools_used", "action_final", "n_llm_calls"]
        with pd.option_context("display.width", 200, "display.max_colwidth", 70):
            print(df[cols].to_string(index=False))
        print(pd.crosstab(df.true, df.pred))
    return out


if __name__ == "__main__":
    for f in sys.argv[1:]:
        print(summarize(Path(f)))
