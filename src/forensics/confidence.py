"""Evidence-based confidence (DECISIONS D4): f_theta in the brief's notation.

Maps whatever evidence has been collected so far to calibrated class probabilities.
The LLM's own stated confidence is never used.

Training (train split) with random tool masking, so the model handles partial evidence:
a case seen with fewer tools gets less confident probabilities. Calibration and the
abstention threshold are fitted on the validation split.

Classes: C0 (no sensor fault) and C1..C5. NOFAULT episodes are trained as C0; at scoring
time C0 and C5 are both accepted for them (DECISIONS D13).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

from .tools import FEATURE_TOOLS

CLASSES = ["C0", "C1", "C2", "C3", "C4", "C5"]


def to_class(label: str) -> str:
    return "C0" if label == "NOFAULT" else label


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.split(".")[0] in FEATURE_TOOLS]


def mask_tools(X: pd.DataFrame, keep: set[str]) -> pd.DataFrame:
    X = X.copy()
    for c in X.columns:
        if c.split(".")[0] not in keep:
            X[c] = np.nan
    return X


@dataclass
class ConfidenceModel:
    model: HistGradientBoostingClassifier
    columns: list[str]
    calibrators: list[IsotonicRegression]
    threshold: float = 0.8

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.model.predict_proba(X[self.columns])
        cal = np.column_stack([c.predict(raw[:, k]) for k, c in enumerate(self.calibrators)])
        cal = np.clip(cal, 1e-6, None)
        return cal / cal.sum(1, keepdims=True)

    def from_ledger(self, values_by_tool: dict[str, dict]) -> dict[str, float]:
        """Probabilities given the evidence collected so far ({tool: values})."""
        row = {c: np.nan for c in self.columns}
        for tool, vals in values_by_tool.items():
            for k, v in vals.items():
                c = f"{tool}.{k}"
                if c in row and v is not None and not isinstance(v, (list, dict)):
                    row[c] = float(v)
        p = self.predict_proba(pd.DataFrame([row]))[0]
        return dict(zip(CLASSES, p.round(4)))


def _augment(X: pd.DataFrame, y: np.ndarray, rng, copies: int):
    """Original rows plus `copies` versions in which a random subset of tools is hidden."""
    tools = list(FEATURE_TOOLS)
    col_tool = np.array([tools.index(c.split(".")[0]) for c in X.columns])
    Xs, ys = [X], [y]
    n, T = len(X), len(tools)
    for _ in range(copies):
        k = rng.integers(1, T, size=n)                        # keep 1..T-1 tools per row
        order = np.argsort(rng.random((n, T)), axis=1)
        keep = np.zeros((n, T), bool)
        keep[np.arange(n)[:, None], order] = np.arange(T)[None, :] < k[:, None]
        vals = X.to_numpy(dtype=float).copy()
        vals[~keep[:, col_tool]] = np.nan
        Xs.append(pd.DataFrame(vals, columns=X.columns))
        ys.append(y)
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys)


def train_confidence(feats: pd.DataFrame, seed: int = 0, copies: int = 3,
                     target_accuracy: float = 0.95) -> ConfidenceModel:
    cols = feature_columns(feats)
    tr = feats[feats.split == "train"]
    va = feats[feats.split == "val"]
    rng = np.random.default_rng(seed)
    Xtr, ytr = _augment(tr[cols].reset_index(drop=True), tr.label.map(to_class).to_numpy(), rng, copies)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=seed,
                                         class_weight="balanced")
    clf.fit(Xtr, ytr)
    assert list(clf.classes_) == CLASSES

    # calibrate on val (also with masking, so calibration holds for partial evidence)
    Xva, yva = _augment(va[cols].reset_index(drop=True), va.label.map(to_class).to_numpy(),
                        np.random.default_rng(seed + 1), copies)
    raw = clf.predict_proba(Xva)
    cals = []
    for k, c in enumerate(CLASSES):
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        iso.fit(raw[:, k], (yva == c).astype(float))
        cals.append(iso)
    cm = ConfidenceModel(clf, cols, cals)

    # abstention threshold: smallest confidence at which answered cases reach target accuracy (val)
    p = cm.predict_proba(Xva)
    conf, pred = p.max(1), np.array(CLASSES)[p.argmax(1)]
    ok = pred == yva
    cm.threshold = 0.5
    for th in np.arange(0.5, 0.99, 0.01):
        sel = conf >= th
        if sel.sum() >= 50 and ok[sel].mean() >= target_accuracy:
            cm.threshold = float(round(th, 2))
            break
    return cm
