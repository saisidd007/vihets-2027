"""Non-LLM comparison methods (DECISIONS D11) and the H1 / H2 reference experiments.

All methods read the saved evidence features (features.csv.gz), i.e. the same tool outputs the
agents can request, computed causally at decision time. Everything is fitted / tuned on the
train split (thresholds for abstention on val); the test split is only scored.

Methods
  Statistical detectors -> diagnosis: robust z-score, Hampel filter, CUSUM change-point.
      Each detector decides "anomalous or not"; anomalous cases are then labelled by one shared,
      documented rule cascade (rule_cascade) whose thresholds are tuned on train.
  Classic ML: Isolation Forest, One-Class SVM (unsupervised detectors -> same rule cascade),
      Random Forest, XGBoost (supervised 6-class classifiers).
  Fixed pipeline (H2 reference): tools in agents.FIXED_ORDER, first k only (k = 1..7),
      decided by the rule cascade (fixed_rules) or by XGBoost trained on exactly those tools (fixed_xgb).
  H1: RF / XGBoost on temporal-only, spatial-only and combined features.

Scoring rule (DECISIONS D13): for NOFAULT cases, predicting C0 or C5 is correct.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from xgboost import XGBClassifier

from .confidence import CLASSES, to_class
from .tools import TEMPORAL_TOOLS, SPATIAL_TOOLS, FEATURE_TOOLS

SENSOR_FAULTS = ["C1", "C2", "C3", "C4"]
TOOL_GROUPS = {"temporal": TEMPORAL_TOOLS, "spatial": SPATIAL_TOOLS, "combined": FEATURE_TOOLS}


# ============================================================================ data helpers
def feature_cols(df, tools=FEATURE_TOOLS):
    return [c for c in df.columns if c.split(".")[0] in tools]


def split(df, name):
    return df[df.split == name].reset_index(drop=True)


def y_class(df):
    return df.label.map(to_class).to_numpy()


def is_sensor_fault(df):
    return df.label.isin(SENSOR_FAULTS).to_numpy()


# ============================================================================ scoring
def credited_truth(labels, pred):
    """True class used for P/R/F1: NOFAULT counts as whichever of C0/C5 was predicted, else C0."""
    labels = np.asarray(labels)
    pred = np.asarray(pred)
    out = np.array([to_class(l) for l in labels], dtype=object)
    nf = (labels == "NOFAULT") & np.isin(pred, ["C0", "C5"])
    out[nf] = pred[nf]
    return out


def is_correct(labels, pred):
    return credited_truth(labels, pred) == np.asarray(pred)


def brier(labels, proba):
    """Multi-class Brier; for NOFAULT the C0 and C5 probabilities are pooled (either is correct)."""
    labels = np.asarray(labels)
    P = np.asarray(proba, float)
    Y = np.zeros_like(P)
    for k, c in enumerate(CLASSES):
        Y[:, k] = [to_class(l) == c for l in labels]
    b = ((P - Y) ** 2).sum(1)
    nf = labels == "NOFAULT"
    i0, i5 = CLASSES.index("C0"), CLASSES.index("C5")
    rest = np.delete(P[nf], [i0, i5], axis=1)
    b[nf] = (P[nf, i0] + P[nf, i5] - 1) ** 2 + (rest ** 2).sum(1)
    return float(b.mean())


def ece(labels, proba, bins=10):
    P = np.asarray(proba, float)
    conf = P.max(1)
    ok = is_correct(labels, np.array(CLASSES)[P.argmax(1)]).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)


def choose_threshold(labels_val, proba_val, target=0.95):
    """Smallest confidence threshold whose selective accuracy on VAL reaches the target."""
    P = np.asarray(proba_val)
    conf, ok = P.max(1), is_correct(labels_val, np.array(CLASSES)[P.argmax(1)])
    for th in np.arange(0.3, 0.995, 0.01):
        sel = conf >= th
        if sel.sum() >= 50 and ok[sel].mean() >= target:
            return float(round(th, 2))
    return 0.99


def metrics(labels, pred, proba=None, threshold=None, n_boot=1000, seed=0) -> dict:
    labels, pred = np.asarray(labels), np.asarray(pred)
    ok = is_correct(labels, pred)
    tr = credited_truth(labels, pred)
    p, r, f, _ = precision_recall_fscore_support(tr, pred, labels=CLASSES, average="macro", zero_division=0)
    out = {"n": len(labels), "accuracy": ok.mean(), "macro_precision": p, "macro_recall": r, "macro_f1": f}
    rng = np.random.default_rng(seed)
    accs, f1s = [], []
    for _ in range(n_boot):
        b = rng.integers(0, len(labels), len(labels))
        accs.append(ok[b].mean())
        f1s.append(precision_recall_fscore_support(tr[b], pred[b], labels=CLASSES, average="macro",
                                                   zero_division=0)[2])
    out["accuracy_ci_lo"], out["accuracy_ci_hi"] = np.percentile(accs, [2.5, 97.5])
    out["macro_f1_ci_lo"], out["macro_f1_ci_hi"] = np.percentile(f1s, [2.5, 97.5])
    if proba is not None:
        out["brier"] = brier(labels, proba)
        out["ece"] = ece(labels, proba)
        if threshold is not None:
            sel = np.asarray(proba).max(1) >= threshold
            out["threshold"] = threshold
            out["coverage"] = sel.mean()
            out["selective_accuracy"] = ok[sel].mean() if sel.any() else np.nan
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


def confusion(labels, pred) -> pd.DataFrame:
    return pd.crosstab(pd.Series(labels, name="true"), pd.Series(pred, name="pred"))


# ============================================================================ rule cascade
DEFAULT_RULES = {"m1": 1, "f1": 4, "s1": 0.2, "d1": 4, "d2": 1.0}
RULE_GRID = {"m1": [1, 2, 3], "f1": [3, 4, 5, 6, 8], "s1": [0.1, 0.2, 0.3, 0.5],
             "d1": [2, 4, 6, 8], "d2": [0.5, 1.0, 2.0, 3.0]}


def _col(df, name):
    return df[name].to_numpy(dtype=float) if name in df else np.full(len(df), np.nan)


def rule_cascade(df: pd.DataFrame, th: dict = DEFAULT_RULES) -> np.ndarray:
    """Documented decision list over tool features. Rules whose features are missing (tool not run) are skipped.

      1. >= m1 missing readings at this sensor in the last hour, and < half the network missing -> C4
      2. the same value repeated >= f1 times (now or within the last 3 h)                       -> C2
      3. >= s1 of trusted neighbours slowed (z<-3), or downstream neighbours slowed first       -> C5
      4. 1-2 isolated Hampel outliers and readings back to normal                               -> C1
      5. >= d1 of the last 12 readings with |z|>3 and (6-h trend |slope| >= d2 mph/h, if known) -> C3
      6. otherwise                                                                              -> C0
    """
    pred = np.full(len(df), "", dtype=object)

    def assign(mask, lab):
        m = np.asarray(mask, bool) & (pred == "")
        pred[m] = lab

    miss, netmiss = _col(df, "missing.n_missing_1h"), _col(df, "missing.frac_network_missing_now")
    assign((miss >= th["m1"]) & ~(netmiss >= 0.5), "C4")
    flat = np.fmax(_col(df, "flatline.flat_run_now"), _col(df, "flatline.longest_flat_run_3h"))
    assign(flat >= th["f1"], "C2")
    slow = _col(df, "neighbour_consensus.frac_trusted_slow")
    prop = (_col(df, "propagation.n_down_slowed") >= 1) & (_col(df, "propagation.frac_consistent") >= 0.5)
    assign((slow >= th["s1"]) | prop, "C5")
    run, back = _col(df, "spike.max_outlier_run"), _col(df, "spike.back_to_normal_now")
    assign((run >= 1) & (run <= 2) & (back == 1), "C1")
    nz, slope = _col(df, "deviation.n_abs_z_gt3_1h"), _col(df, "drift.slope_mph_per_h")
    trend_ok = np.where(np.isnan(slope), True, np.abs(slope) >= th["d2"])
    assign((nz >= th["d1"]) & trend_ok, "C3")
    pred[pred == ""] = "C0"
    return pred


def _macro_f1(labels, pred):
    return precision_recall_fscore_support(credited_truth(labels, pred), pred, labels=CLASSES,
                                           average="macro", zero_division=0)[2]


def tune_rules(df_train: pd.DataFrame, passes: int = 3) -> dict:
    """Coordinate search of the cascade thresholds on TRAIN (maximise macro-F1): one threshold at a
    time over its grid, others fixed, repeated until nothing improves (at most `passes` rounds)."""
    labels = df_train.label.to_numpy()
    best = dict(DEFAULT_RULES)
    best_f1 = _macro_f1(labels, rule_cascade(df_train, best))
    for _ in range(passes):
        improved = False
        for key, grid in RULE_GRID.items():
            for v in grid:
                th = {**best, key: v}
                f1 = _macro_f1(labels, rule_cascade(df_train, th))
                if f1 > best_f1 + 1e-9:
                    best, best_f1, improved = th, f1, True
        if not improved:
            break
    return best


# ============================================================================ detectors
def detector_scores(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Anomaly score per feature-based statistical detector (higher = more anomalous)."""
    z = np.fmax(np.abs(_col(df, "deviation.z_min_1h")), np.abs(_col(df, "deviation.z_max_1h")))
    return {"robust_z": np.nan_to_num(z, nan=0.0),
            "hampel": np.nan_to_num(_col(df, "spike.n_outliers_2h"), nan=0.0)}


def cusum_scores(df: pd.DataFrame, Xc, ts, ref, window: int = 24, k: float = 0.5) -> np.ndarray:
    """Two-sided CUSUM change-point statistic on the robust z of the last `window` readings (causal:
    only readings up to t_decide). Missing readings contribute z = 0."""
    out = np.zeros(len(df))
    for n, r in enumerate(df.itertuples()):
        t, i = int(r.t_decide), int(r.sensor)
        idx = np.arange(max(t - window + 1, 0), t + 1)
        x = Xc[idx, i].astype(float)
        e, s = ref.expected(ts, idx, i)
        z = np.where(x > 0, (x - e) / s, 0.0)
        sp = sn = best = 0.0
        for v in z:
            sp, sn = max(0.0, sp + v - k), max(0.0, sn - v - k)
            best = max(best, sp, sn)
        out[n] = best
    return out


def best_threshold(score, positive):
    """Threshold maximising balanced accuracy (fit on train)."""
    qs = np.unique(np.quantile(score, np.linspace(0.01, 0.99, 99)))
    best, best_ba = qs[0], -1.0
    for q in qs:
        hit = score >= q
        ba = 0.5 * (hit[positive].mean() + (~hit[~positive]).mean())
        if ba > best_ba:
            best, best_ba = q, ba
    return float(best)


def detection_metrics(score, positive, thr) -> dict:
    hit = score >= thr
    return {"auroc": round(float(roc_auc_score(positive, score)), 4), "threshold": round(thr, 3),
            "recall_sensor_faults": round(float(hit[positive].mean()), 4),
            "false_alarm_rate": round(float(hit[~positive].mean()), 4),
            "balanced_accuracy": round(float(0.5 * (hit[positive].mean() + (~hit[~positive]).mean())), 4)}


def gated_diagnosis(score, thr, df, rules):
    """Detector says 'normal' -> C0; otherwise the rule cascade labels the case."""
    pred = rule_cascade(df, rules)
    pred[score < thr] = "C0"
    return pred


# ============================================================================ ML models
class _Imputer:
    """Median imputation + missing-value indicators (tools not run / no valid data)."""

    def fit(self, X):
        med = np.nanmedian(X, 0)
        self.med = np.where(np.isfinite(med), med, 0.0)
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        return np.hstack([np.where(np.isnan(X), self.med, X), np.isnan(X).astype(float)])


def unsupervised_scores(train, others: dict, cols, seed=0):
    """Isolation Forest and One-Class SVM fitted on TRAIN cases that are not sensor faults.
    Returns {model: {name: scores}} for train and every frame in `others`."""
    imp = _Imputer().fit(train[cols].to_numpy(float))
    Xtr = imp.transform(train[cols].to_numpy(float))
    normal = ~is_sensor_fault(train)
    sc = StandardScaler().fit(Xtr[normal])
    iso = IsolationForest(n_estimators=300, random_state=seed).fit(sc.transform(Xtr[normal]))
    rng = np.random.default_rng(seed)
    sub = rng.choice(np.flatnonzero(normal), size=min(3000, int(normal.sum())), replace=False)
    oc = OneClassSVM(nu=0.05, gamma="scale").fit(sc.transform(Xtr[sub]))
    out = {}
    for name, m in (("isolation_forest", iso), ("one_class_svm", oc)):
        def f(d, m=m):
            return -m.decision_function(sc.transform(imp.transform(d[cols].to_numpy(float))))
        out[name] = {"train": f(train), **{k: f(v) for k, v in others.items()}}
    return out


def fit_classifier(kind, train, cols, seed=0):
    """Supervised 6-class classifier. Returns predict_proba(df) -> (n, 6) in CLASSES order."""
    y = np.array([CLASSES.index(c) for c in y_class(train)])
    counts = np.bincount(y, minlength=len(CLASSES))
    w = len(y) / (len(CLASSES) * counts[y])
    if kind == "xgboost":
        m = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.08, subsample=0.9,
                          colsample_bytree=0.9, random_state=seed, n_jobs=4, tree_method="hist")
        m.fit(train[cols].to_numpy(float), y, sample_weight=w)
        return lambda d: m.predict_proba(d[cols].to_numpy(float))
    imp = _Imputer().fit(train[cols].to_numpy(float))
    m = RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced",
                               random_state=seed, n_jobs=4)
    m.fit(imp.transform(train[cols].to_numpy(float)), y)
    return lambda d: m.predict_proba(imp.transform(d[cols].to_numpy(float)))


def proba_to_pred(P):
    return np.array(CLASSES)[np.asarray(P).argmax(1)]


def mask_to_tools(df, tools):
    """Hide the outputs of tools that were not run (as if the pipeline never called them)."""
    d = df.copy()
    for c in feature_cols(d):
        if c.split(".")[0] not in tools:
            d[c] = np.nan
    return d
