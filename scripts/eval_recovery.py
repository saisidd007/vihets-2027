"""Recovery evaluation: the recovery module on its own (oracle diagnosis, no LLM) and any agent runs.

Usage:  python scripts/eval_recovery.py --seeds 0 1 2
Writes outputs/recovery/oracle_seed{N}.csv, oracle_summary.csv, agent_runs.csv, summary.md
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics import config as C  # noqa: E402
from forensics.evaluate import oracle_recovery, summarize_oracle, score_run_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = ap.parse_args()
    out = C.OUTPUTS / "recovery"
    out.mkdir(parents=True, exist_ok=True)

    tables = []
    for s in args.seeds:
        if not (C.DATA_PROCESSED / f"seed{s}" / "features.csv.gz").exists():
            print(f"seed {s}: features missing, skipped")
            continue
        df = oracle_recovery(s, "test")
        df.to_csv(out / f"oracle_seed{s}.csv", index=False)
        t = summarize_oracle(df)
        t["seed"] = s
        tables.append(t.reset_index())
    summ = pd.concat(tables)
    mean = summ.drop(columns="seed").groupby("label").mean().round(3)
    summ.to_csv(out / "oracle_summary_by_seed.csv", index=False)
    mean.to_csv(out / "oracle_summary.csv")

    runs = []
    for f in sorted((C.OUTPUTS / "runs").glob("*.jsonl")):
        s, _ = score_run_file(f)
        s["file"] = f.name
        runs.append(s)
    if runs:
        pd.DataFrame(runs).to_csv(out / "agent_runs.csv", index=False)

    md = ["# Recovery evaluation", "",
          f"Seeds: {', '.join(map(str, sorted(set(summ.seed))))}. Test split. Oracle = true diagnosis + preferred "
          "action from the D9 table, passed through the safety rules (no LLM). MAE in mph, on the corrupted "
          "readings only, against the original clean data.", "",
          "| label | n | safety accepts | estimator MAE | normal-profile fill MAE | last-good hold MAE | "
          "MAE if accepted | MAE if rejected |", "|---|---|---|---|---|---|---|---|"]
    for lab, r in mean.iterrows():
        md.append(f"| {lab} | {r.n:.0f} | {r.safety_accepts_action:.1%} | {r.get('est_mae', float('nan')):.2f} | "
                  f"{r.get('profile_mae', float('nan')):.2f} | {r.get('lastgood_mae', float('nan')):.2f} | "
                  f"{r.get('est_mae_if_accepted', float('nan')):.2f} | {r.get('est_mae_if_rejected', float('nan')):.2f} |")
    if runs:
        md += ["", "## Agent runs", "", "```", json.dumps(runs, indent=1), "```"]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:len(md) if not runs else md.index("## Agent runs")]))


if __name__ == "__main__":
    main()
