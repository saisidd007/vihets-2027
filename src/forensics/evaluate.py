"""Recovery evaluation (DECISIONS D9, brief s10 'Recovery quality'). Scoring only.

Works on
  * agent run files (outputs/runs/*.jsonl) via score_run_file / score_recovery, and
  * a non-LLM 'oracle' recovery policy (true diagnosis -> preferred action) via oracle_recovery,
    which tests the recovery module (estimator + safety rules) on its own.

Reconstruction error is measured against the ORIGINAL clean data, which is allowed here because
this is scoring, never input to any method. It is computed only for sensor faults (C1-C4): for
C5 the injected jam is the simulated "real" traffic, so the original is not the truth there.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .data import load_dataset
from .recovery import ACCEPTABLE, verify_action
from .tools import CausalView, ToolContext

SENSOR_FAULTS = ("C1", "C2", "C3", "C4")
NOT_FAULTY = ("NOFAULT", "C0", "C5")
RULES = ("rule 1", "rule 2", "rule 3", "rule 4")

# Preferred action per TRUE label for the oracle policy (D9 table; Estimate wherever it is
# acceptable so that the estimator itself gets exercised).
ORACLE_ACTION = {"C1": "Estimate", "C2": "Estimate", "C3": "Estimate", "C4": "Estimate",
                 "C5": "Keep", "NOFAULT": "Keep", "C0": "Keep"}


@dataclass
class EvalData:
    ds: object
    Xc: np.ndarray
    log: pd.DataFrame
    ep: pd.DataFrame          # indexed by episode_id
    ref: object


@lru_cache(maxsize=4)
def load_eval_data(seed: int = 0) -> EvalData:
    d = C.DATA_PROCESSED / f"seed{seed}"
    ds = load_dataset()
    Xc = np.load(d / "corrupted.npy")
    log = pd.read_csv(d / "answer_log.csv").set_index("inj_id")
    ep = pd.read_csv(d / "episodes.csv").set_index("episode_id")
    with open(d / "reference.pkl", "rb") as f:
        ref = pickle.load(f)
    return EvalData(ds, Xc, log, ep, ref)


def _rule_triggers(checks) -> list[str]:
    """Rules that changed the action (check lines containing '->')."""
    out = []
    for c in checks or []:
        if "->" in c:
            for r in RULES:
                if c.startswith(r):
                    out.append(r)
                    break
            else:
                out.append("other")
    return out


def reconstruction_error(E: EvalData, episode_id: int, est) -> dict:
    """Error of an estimate over [t_alert, t_decide] against the original clean data."""
    e = E.ep.loc[episode_id]
    if est is None or e.label not in SENSOR_FAULTS:
        return {"mae_corrupted": np.nan, "rmse_corrupted": np.nan, "mae_window": np.nan, "n_corrupted": 0}
    t0, t1 = int(e.t_alert), int(e.t_decide)
    est = np.asarray(est, dtype=float)
    truth = E.ds.X[t0:t1 + 1, int(e.sensor)]
    valid = truth > 0
    inj = E.log.loc[int(e.inj_id)]
    steps = np.arange(t0, t1 + 1)
    corrupted = (steps >= inj.start) & (steps < inj.end) & valid
    err = est - truth
    return {
        "mae_corrupted": float(np.abs(err[corrupted]).mean()) if corrupted.any() else np.nan,
        "rmse_corrupted": float(np.sqrt((err[corrupted] ** 2).mean())) if corrupted.any() else np.nan,
        "mae_window": float(np.abs(err[valid]).mean()) if valid.any() else np.nan,
        "n_corrupted": int(corrupted.sum()),
    }


def score_recovery(df: pd.DataFrame, seed: int = 0) -> tuple[dict, pd.DataFrame]:
    """df needs episode_id, action_final, estimate, action_checks. Returns (summary, per-case table)."""
    E = load_eval_data(seed)
    df = df.copy()
    df["true"] = df.episode_id.map(E.ep.label)
    # (a) strict: the final action suits the TRUE label
    df["action_ok"] = [a in ACCEPTABLE.get(t, set()) for t, a in zip(df.true, df.action_final)]
    # (b) decision-consistent: after an abstention (C6) the intended action is Flag (D9)
    pred = df["pred"] if "pred" in df else pd.Series([None] * len(df))
    df["action_ok_consistent"] = [(a == "Flag") if p == "C6" else ok
                                  for p, a, ok in zip(pred, df.action_final, df.action_ok)]
    df["answered"] = pred.ne("C6").to_numpy() if "pred" in df else True
    rec = [reconstruction_error(E, int(i), est) if a == "Estimate" else
           {"mae_corrupted": np.nan, "rmse_corrupted": np.nan, "mae_window": np.nan, "n_corrupted": 0}
           for i, a, est in zip(df.episode_id, df.action_final, df.estimate)]
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(rec)], axis=1)
    df["triggers"] = df.action_checks.map(_rule_triggers)

    not_faulty = df.true.isin(NOT_FAULTY)
    c5 = df.true == "C5"
    trig = pd.Series([t for ts in df.triggers for t in ts]).value_counts().to_dict()
    est = df[df.action_final == "Estimate"]
    summary = {
        "n": len(df),
        "action_accuracy": _r(df.action_ok.mean()),
        "action_accuracy_consistent": _r(df.action_ok_consistent.mean()),
        "action_accuracy_answered_only": _r(df.action_ok[df.answered].mean()) if df.answered.any() else None,
        "n_answered": int(df.answered.sum()),
        "action_accuracy_by_label": {k: _r(v) for k, v in df.groupby("true").action_ok.mean().items()},
        "unnecessary_exclusion_rate": _r((df.action_final[not_faulty] == "Ignore").mean()) if not_faulty.any() else None,
        "c5_suppression_rate": _r(df.action_final[c5].isin(["Estimate", "Ignore"]).mean()) if c5.any() else None,
        "n_estimates": len(est),
        "recon_mae_corrupted": _r(est.mae_corrupted.mean()),
        "recon_rmse_corrupted": _r(np.sqrt((est.rmse_corrupted ** 2).mean())),
        "recon_mae_window": _r(est.mae_window.mean()),
        "rule_triggers": {r: int(trig.get(r, 0)) for r in RULES + ("other",)},
    }
    return summary, df


def score_run_file(path: Path, seed: int = 0) -> tuple[dict, pd.DataFrame]:
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    return score_recovery(pd.DataFrame(rows), seed)


def oracle_recovery(seed: int = 0, split: str = "test", episode_ids=None) -> pd.DataFrame:
    """Run the recovery module with the TRUE diagnosis and its preferred action (no LLM).

    Also computes two simple references on the same window, for comparison:
      profile_fill - the sensor's normal value for that time of day
      last_good    - the last reading before the alert, held constant
    """
    E = load_eval_data(seed)
    feats = pd.read_csv(C.DATA_PROCESSED / f"seed{seed}" / "features.csv.gz",
                        usecols=["episode_id", "split", "label"])
    sel = feats[(feats.split == split) & feats.label.isin(SENSOR_FAULTS + ("C5",))]
    if episode_ids is not None:
        sel = sel[sel.episode_id.isin(episode_ids)]
    rows = []
    for r in sel.itertuples():
        e = E.ep.loc[r.episode_id]
        t0, t1, i = int(e.t_alert), int(e.t_decide), int(e.sensor)
        ctx = ToolContext(CausalView(E.Xc, E.ds.timestamps, t1), E.ds.net, E.ref)
        action = ORACLE_ACTION[r.label]
        v = verify_action(ctx, i, r.label, action, t0, t1)
        row = {"episode_id": r.episode_id, "label": r.label, "proposed": action, "final": v["final"],
               "accepted": v["final"] == action, "triggers": _rule_triggers(v["checks"])}
        if r.label in SENSOR_FAULTS:
            # the estimator's output even if the safety rules rejected it, to see whether rejection was right
            from .recovery import estimate
            raw, used = estimate(ctx, i, t0, t1)
            row.update({f"est_{k}": v for k, v in reconstruction_error(E, r.episode_id, raw).items()})
            idx = np.arange(t0, t1 + 1)
            prof, _ = E.ref.expected(E.ds.timestamps, idx, i)
            row.update({f"profile_{k}": v for k, v in reconstruction_error(E, r.episode_id, prof).items()
                        if k != "n_corrupted"})
            prev = E.Xc[:t0, i]
            good = prev[prev > 0]
            hold = np.full(len(idx), good[-1] if len(good) else prof[0])
            row.update({f"lastgood_{k}": v for k, v in reconstruction_error(E, r.episode_id, hold).items()
                        if k != "n_corrupted"})
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_oracle(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("label")
    out = pd.DataFrame({"n": g.size(), "safety_accepts_action": g.accepted.mean().round(3)})
    for p in ("est", "profile", "lastgood"):
        c = f"{p}_mae_corrupted"
        if c in df:
            out[f"{p}_mae"] = g[c].mean().round(2)
            # MAE of the estimator split by whether the safety rules accepted it
    if "est_mae_corrupted" in df:
        out["est_mae_if_accepted"] = df[df.accepted].groupby("label").est_mae_corrupted.mean().round(2)
        out["est_mae_if_rejected"] = df[~df.accepted].groupby("label").est_mae_corrupted.mean().round(2)
    return out


def _r(x, nd=3):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), nd)
