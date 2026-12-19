"""Step 5a: train the evidence-based confidence model (train split), calibrate on val,
and build the few-shot examples (train split).

Usage:  python scripts/train_confidence.py --seed 0
Writes data/processed/seed{N}/confidence.pkl and fewshot.txt
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics import config as C  # noqa: E402
from forensics.confidence import CLASSES, to_class, train_confidence, mask_tools  # noqa: E402
from forensics.data import load_dataset  # noqa: E402
from forensics.fewshot import build_fewshot  # noqa: E402
from forensics.tools import TEMPORAL_TOOLS, SPATIAL_TOOLS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    d = C.DATA_PROCESSED / f"seed{args.seed}"
    feats = pd.read_csv(d / "features.csv.gz")
    conf = train_confidence(feats, seed=args.seed)
    with open(d / "confidence.pkl", "wb") as f:
        pickle.dump(conf, f)
    print("abstention threshold (from val):", conf.threshold)

    # sanity check on val only (the test split is kept for the final experiments)
    va = feats[feats.split == "val"]
    y = va.label.map(to_class).to_numpy()
    for name, keep in [("all tools", set(TEMPORAL_TOOLS + SPATIAL_TOOLS)),
                       ("temporal only", set(TEMPORAL_TOOLS)), ("spatial only", set(SPATIAL_TOOLS))]:
        p = conf.predict_proba(mask_tools(va[conf.columns], keep))
        pred = np.array(CLASSES)[p.argmax(1)]
        nf = va.label.to_numpy() == "NOFAULT"
        ok = (pred == y) | (nf & (pred == "C5"))
        sel = p.max(1) >= conf.threshold
        print(f"val {name:14s} acc={ok.mean():.3f}  coverage@thr={sel.mean():.3f}  "
              f"selective acc={ok[sel].mean() if sel.any() else float('nan'):.3f}")

    ds = load_dataset()
    Xc = np.load(d / "corrupted.npy")
    with open(d / "reference.pkl", "rb") as f:
        ref = pickle.load(f)
    fs = build_fewshot(Xc, ds, ref, feats, conf, seed=args.seed)
    (d / "fewshot.txt").write_text(fs, encoding="utf-8")
    print(fs)


if __name__ == "__main__":
    main()
