"""Non-LLM baselines, H1 experiment and the fixed-pipeline budget curve (H2 reference).

Usage:  python scripts/run_baselines.py --seeds 0 1 2
Writes outputs/baselines/:
  results_seed{N}.csv      one row per method (test split): accuracy, macro P/R/F1 (+95% bootstrap CI),
                           Brier, ECE, coverage / selective accuracy at the val-chosen threshold
  detection_seed{N}.csv    detectors: AUROC, recall of sensor faults, false-alarm rate (test)
  confusion_seed{N}/*.csv  confusion matrices
  budget_curve_seed{N}.csv fixed pipeline accuracy vs number of tools k
  results_all_seeds.csv    mean and 95% CI across seeds;  summary.md
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics import config as C  # noqa: E402
from forensics import baselines as B  # noqa: E402
from forensics.agents import FIXED_ORDER  # noqa: E402  (read-only)
from forensics.data import load_dataset  # noqa: E402

OUT = C.OUTPUTS / "baselines"


def run_seed(seed: int, ds) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    d = C.DATA_PROCESSED / f"seed{seed}"
    feats = pd.read_csv(d / "features.csv.gz")
    tr, va, te = B.split(feats, "train"), B.split(feats, "val"), B.split(feats, "test")
    cols = B.feature_cols(feats)
    rows, det_rows, conf = [], [], {}

    def add(name, group, pred, proba=None, thr=None, extra=None):
        m = B.metrics(te.label, pred, proba, thr, seed=seed)
        rows.append({"seed": seed, "method": name, "group": group, **m, **(extra or {})})
        conf[name] = B.confusion(te.label, pred)

    # ---- rule cascade (tuned on train) ----
    log = lambda m: print(f"[seed {seed}] {m}", flush=True)  # noqa: E731
    rules = B.tune_rules(tr)
    log(f"rules tuned: {rules}")
    add("rule_cascade_only", "statistical", B.rule_cascade(te, rules), extra={"rules": json.dumps(rules)})

    # ---- statistical detectors -> gate + rule cascade ----
    Xc = np.load(d / "corrupted.npy")
    with open(d / "reference.pkl", "rb") as f:
        ref = pickle.load(f)
    s_tr, s_te = B.detector_scores(tr), B.detector_scores(te)
    s_tr["cusum"] = B.cusum_scores(tr, Xc, ds.timestamps, ref)
    s_te["cusum"] = B.cusum_scores(te, Xc, ds.timestamps, ref)

    # ---- unsupervised ML detectors ----
    log("cusum done")
    uns = B.unsupervised_scores(tr, {"test": te}, cols, seed=seed)
    log("unsupervised detectors done")
    for k, v in uns.items():
        s_tr[k], s_te[k] = v["train"], v["test"]

    pos_tr, pos_te = B.is_sensor_fault(tr), B.is_sensor_fault(te)
    names = {"robust_z": "robust_z", "hampel": "hampel_filter", "cusum": "cusum_changepoint",
             "isolation_forest": "isolation_forest", "one_class_svm": "one_class_svm"}
    for k, label in names.items():
        thr = B.best_threshold(s_tr[k], pos_tr)
        det_rows.append({"seed": seed, "detector": label, **B.detection_metrics(s_te[k], pos_te, thr)})
        group = "classic_ml" if k in ("isolation_forest", "one_class_svm") else "statistical"
        add(f"{label}+rules", group, B.gated_diagnosis(s_te[k], thr, te, rules))

    # ---- supervised classifiers; H1 feature groups ----
    for kind in ("random_forest", "xgboost"):
        for gname, tools in B.TOOL_GROUPS.items():
            c = B.feature_cols(feats, tools)
            f = B.fit_classifier(kind, tr, c, seed=seed)
            Pte, Pva = f(te), f(va)
            thr = B.choose_threshold(va.label, Pva)
            add(f"{kind}[{gname}]", "classic_ml" if gname == "combined" else f"H1_{gname}",
                B.proba_to_pred(Pte), Pte, thr)

    log("classifiers done")
    # ---- fixed pipeline budget curve (H2 reference) ----
    curve = []
    for k in range(1, len(FIXED_ORDER) + 1):
        tools = FIXED_ORDER[:k]
        tr_k, va_k, te_k = (B.mask_to_tools(x, tools) for x in (tr, va, te))
        # thresholds tuned once with all tools; rules needing a tool that was not run are skipped
        pr = B.rule_cascade(te_k, rules)
        mr = B.metrics(te.label, pr, n_boot=300, seed=seed)
        f = B.fit_classifier("xgboost", tr_k, B.feature_cols(feats, tools), seed=seed)
        P, Pv = f(te_k), f(va_k)
        mx = B.metrics(te.label, B.proba_to_pred(P), P, B.choose_threshold(va.label, Pv), n_boot=300, seed=seed)
        curve.append({"seed": seed, "k_tools": k, "tools": "+".join(tools),
                      "fixed_rules_accuracy": mr["accuracy"], "fixed_rules_macro_f1": mr["macro_f1"],
                      "fixed_xgb_accuracy": mx["accuracy"], "fixed_xgb_macro_f1": mx["macro_f1"],
                      "fixed_xgb_coverage": mx["coverage"], "fixed_xgb_selective_accuracy": mx["selective_accuracy"]})
        log(f"budget k={k} done")
    return pd.DataFrame(rows), pd.DataFrame(det_rows), pd.DataFrame(curve), conf


def mean_ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    if len(x) == 1:
        return x[0], 0.0
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ds = load_dataset()
    allr, alld, allc = [], [], []
    for s in args.seeds:
        if not (C.DATA_PROCESSED / f"seed{s}" / "features.csv.gz").exists():
            print(f"seed {s}: features missing, skipped")
            continue
        r, dt, cv, conf = run_seed(s, ds)
        r.to_csv(OUT / f"results_seed{s}.csv", index=False)
        dt.to_csv(OUT / f"detection_seed{s}.csv", index=False)
        cv.to_csv(OUT / f"budget_curve_seed{s}.csv", index=False)
        cd = OUT / f"confusion_seed{s}"
        cd.mkdir(exist_ok=True)
        for name, m in conf.items():
            m.to_csv(cd / f"{name.replace('[', '_').replace(']', '')}.csv")
        allr.append(r); alld.append(dt); allc.append(cv)
        print(f"seed {s} done", flush=True)

    R, Dt, Cv = pd.concat(allr), pd.concat(alld), pd.concat(allc)
    seeds = sorted(R.seed.unique())
    agg = []
    for (m, g), grp in R.groupby(["method", "group"], sort=False):
        row = {"method": m, "group": g, "n_seeds": len(grp)}
        for k in ["accuracy", "macro_f1", "macro_precision", "macro_recall", "brier", "ece",
                  "coverage", "selective_accuracy"]:
            if k in grp:
                mu, h = mean_ci(grp[k])
                row[k], row[k + "_ci95"] = round(mu, 4), round(h, 4)
        agg.append(row)
    A = pd.DataFrame(agg)
    A.to_csv(OUT / "results_all_seeds.csv", index=False)
    Dagg = Dt.groupby("detector")[["auroc", "recall_sensor_faults", "false_alarm_rate", "balanced_accuracy"]].mean().round(4)
    Dagg.to_csv(OUT / "detection_all_seeds.csv")
    Cagg = Cv.groupby(["k_tools", "tools"])[[c for c in Cv.columns if c.startswith("fixed_")]].mean().round(4)
    Cagg.to_csv(OUT / "budget_curve_all_seeds.csv")

    def fmt(r, k):
        v, h = r.get(k), r.get(k + "_ci95")
        return "" if pd.isna(v) else (f"{v:.3f} ± {h:.3f}" if h and len(seeds) > 1 else f"{v:.3f}")
    md = ["# Non-LLM baselines (test split)", "",
          f"Seeds: {seeds}. Mean ± 95% CI across seeds (t-interval). Per-seed bootstrap CIs are in results_seed*.csv.",
          "Scoring: NOFAULT cases count as correct for C0 or C5 (D13). Coverage / selective accuracy use a "
          "threshold chosen on val for 95% selective accuracy.", "",
          "## Diagnosis", "", "| method | group | accuracy | macro-F1 | Brier | ECE | coverage | selective acc |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in A.iterrows():
        md.append(f"| {r.method} | {r.group} | {fmt(r, 'accuracy')} | {fmt(r, 'macro_f1')} | {fmt(r, 'brier')} | "
                  f"{fmt(r, 'ece')} | {fmt(r, 'coverage')} | {fmt(r, 'selective_accuracy')} |")
    md += ["", "## Detection (sensor fault C1-C4 vs not)", "", Dagg.to_markdown(), "",
           "## Fixed pipeline: accuracy vs number of tools (H2 reference)", "", Cagg.to_markdown()]
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
