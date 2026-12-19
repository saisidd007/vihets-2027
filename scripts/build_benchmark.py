"""Step 1-2: build the fault-injection benchmark and save it.

Usage:  python scripts/build_benchmark.py --seed 0

Writes data/processed/seed{N}/:
  corrupted.npy     (T, N) speeds with injected faults  -> the ONLY speeds methods may see
  answer_log.csv    one row per injected (sensor, window) -> NEVER given to any method
  clean_mask.npy    (T, N) True where the original reading is trusted
  summary.json      counts and settings, for the paper
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics import config as C  # noqa: E402
from forensics.data import load_dataset  # noqa: E402
from forensics.faults import build_benchmark, FaultParams, DEFAULT_COUNTS  # noqa: E402
from dataclasses import asdict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ds = load_dataset()
    Xc, log, clean = build_benchmark(ds.X, ds.net, ds.splits, seed=args.seed)

    out = C.DATA_PROCESSED / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "corrupted.npy", Xc)
    np.save(out / "clean_mask.npy", clean)
    log.to_csv(out / "answer_log.csv", index=False)

    summary = {
        "seed": args.seed,
        "shape": list(ds.X.shape),
        "time_range": [str(ds.timestamps[0]), str(ds.timestamps[-1])],
        "splits": {k: {"start": a, "end": b, "from": str(ds.timestamps[a]),
                       "to": str(ds.timestamps[b - 1])} for k, (a, b) in ds.splits.items()},
        "original_invalid_fraction": float((ds.X <= 0).mean()),
        "clean_fraction": float(clean.mean()),
        "injections_per_split_label": {s: g.label.value_counts().sort_index().to_dict()
                                       for s, g in log.groupby("split")},
        "jam_events_per_split": log[log.kind == "jam"].groupby("split").event_id.nunique().to_dict(),
        "fault_params": asdict(FaultParams()),
        "counts": {k: asdict(v) for k, v in DEFAULT_COUNTS.items()},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary["injections_per_split_label"], indent=1))
    print("saved to", out)


if __name__ == "__main__":
    main()
