"""Step 3: episodes + evidence features for every split (ready for baselines and the confidence model).

Usage:  python scripts/build_features.py --seed 0

Reads  data/processed/seed{N}/corrupted.npy, answer_log.csv, clean_mask.npy
Writes data/processed/seed{N}/:
  reference.pkl        'what is normal' statistics (train split only)
  episodes.csv         every monitor alert with its label (label is for SCORING only)
  features.csv.gz      tool outputs per episode (+ label) for the modelling subset
  detection.csv        how many injected faults the monitor caught

Modelling subset: every fault episode, plus a random sample of NOFAULT episodes
(the monitor raises far more of these than faults). EXCLUDED episodes are dropped.
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics import config as C  # noqa: E402
from forensics.data import load_dataset  # noqa: E402
from forensics.reference import build_reference  # noqa: E402
from forensics.episodes import build_episodes, label_episodes, detection_report, exclude_original_spikes  # noqa: E402
from forensics.tools import CausalView, ToolContext, feature_vector  # noqa: E402

NOFAULT_SAMPLE = {"train": 6000, "val": 1500, "test": 3000}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    d = C.DATA_PROCESSED / f"seed{args.seed}"

    ds = load_dataset()
    Xc = np.load(d / "corrupted.npy")
    clean = np.load(d / "clean_mask.npy")
    log = pd.read_csv(d / "answer_log.csv")

    ref = build_reference(Xc, ds.timestamps, ds.net, ds.splits["train"])
    with open(d / "reference.pkl", "wb") as f:
        pickle.dump(ref, f)

    eps = [build_episodes(Xc, ds.timestamps, ref, s, lo, hi) for s, (lo, hi) in ds.splits.items()]
    ep = label_episodes(pd.concat(eps, ignore_index=True), log, clean)
    ep.insert(0, "episode_id", np.arange(len(ep)))
    ep.to_csv(d / "episodes.csv", index=False)
    detection_report(ep, log).to_csv(d / "detection.csv")
    print(ep.groupby(["split", "label"]).size().unstack(fill_value=0))

    rng = np.random.default_rng(args.seed)
    parts = []
    for s, g in ep.groupby("split"):
        faults = g[g.label.str.startswith("C")]
        nf = g[g.label == "NOFAULT"]
        nf = nf.iloc[rng.choice(len(nf), size=min(len(nf), NOFAULT_SAMPLE[s]), replace=False)]
        parts += [faults, nf]
    sub = pd.concat(parts).sort_values("episode_id")

    rows, t0 = [], time.time()
    for k, r in enumerate(sub.itertuples()):
        ctx = ToolContext(CausalView(Xc, ds.timestamps, r.t_decide), ds.net, ref)
        f = feature_vector(ctx, r.sensor)
        f.update(episode_id=r.episode_id, split=r.split, sensor=r.sensor,
                 t_decide=r.t_decide, label=r.label)
        rows.append(f)
        if (k + 1) % 2000 == 0:
            print(f"{k + 1}/{len(sub)} episodes, {time.time() - t0:.0f}s", flush=True)
    feats = pd.DataFrame(rows)
    front = ["episode_id", "split", "sensor", "t_decide", "label"]
    feats = feats[front + [c for c in feats.columns if c not in front]]
    ep, feats, n_ex = exclude_original_spikes(ep, feats)          # DECISIONS D16
    print(f"excluded {n_ex} no-fault alerts with a spike-like glitch in the original data")
    ep.to_csv(d / "episodes.csv", index=False)
    feats.to_csv(d / "features.csv.gz", index=False)
    print(feats.groupby(["split", "label"]).size().unstack(fill_value=0))
    print("saved to", d)


if __name__ == "__main__":
    main()
