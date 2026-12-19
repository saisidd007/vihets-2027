import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics import recovery  # noqa: E402
from forensics.evaluate import (load_eval_data, reconstruction_error, score_recovery,  # noqa: E402
                                oracle_recovery, _rule_triggers)
from forensics.tools import CausalView, ToolContext  # noqa: E402


@pytest.fixture(scope="module")
def E():
    return load_eval_data(0)


def _ep(E, label):
    return E.ep[(E.ep.label == label) & (E.ep.split == "test")].iloc[0]


def test_reconstruction_error_zero_for_perfect_estimate(E):
    e = _ep(E, "C1")
    truth = E.ds.X[int(e.t_alert):int(e.t_decide) + 1, int(e.sensor)]
    r = reconstruction_error(E, int(e.name), truth)
    assert r["mae_window"] == pytest.approx(0.0)
    assert np.isnan(r["mae_corrupted"]) or r["mae_corrupted"] == pytest.approx(0.0)


def test_reconstruction_error_not_scored_for_jams(E):
    e = _ep(E, "C5")
    r = reconstruction_error(E, int(e.name), np.zeros(int(e.t_decide - e.t_alert) + 1))
    assert np.isnan(r["mae_corrupted"]) and r["n_corrupted"] == 0


def test_score_recovery_rates(E):
    ids = {lab: int(_ep(E, lab).name) for lab in ["NOFAULT", "C5", "C1", "C4"]}
    df = pd.DataFrame([
        {"episode_id": ids["NOFAULT"], "action_final": "Ignore", "estimate": None, "action_checks": []},
        {"episode_id": ids["C5"], "action_final": "Keep", "estimate": None,
         "action_checks": ["rule 1: ... -> Keep"]},
        {"episode_id": ids["C1"], "action_final": "Estimate", "estimate": None, "action_checks": []},
        {"episode_id": ids["C4"], "action_final": "Flag", "estimate": None, "action_checks": []},
    ])
    s, _ = score_recovery(df)
    assert s["action_accuracy"] == pytest.approx(0.5)          # C5 Keep and C1 Estimate are right
    assert s["unnecessary_exclusion_rate"] == pytest.approx(0.5)  # Ignore on NOFAULT, of {NOFAULT, C5}
    assert s["c5_suppression_rate"] == 0.0
    assert s["rule_triggers"]["rule 1"] == 1


def test_rule_trigger_parsing():
    assert _rule_triggers(["rule 2 back-test: err 9 mph -> Flag", "rule 3: estimate within plausible speeds"]) == ["rule 2"]


def test_rule3_checks_unclipped_estimate(E, monkeypatch):
    """Regression: rule 3 used to check an already-clipped estimate and could never fire."""
    e = _ep(E, "C1")
    ctx = ToolContext(CausalView(E.Xc, E.ds.timestamps, int(e.t_decide)), E.ds.net, E.ref)
    monkeypatch.setattr(recovery, "backtest", lambda *a, **k: {"ok": True, "reason": "ok", "mae": 0.0})
    real = recovery.estimate

    def fake(ctx_, i, t0, t1, exclude=(), clip=True):
        est, n = real(ctx_, i, t0, t1, exclude, clip=False)
        est = est.copy(); est[0] = 150.0
        return (np.clip(est, *recovery.SPEED_BOUNDS) if clip else est), n
    monkeypatch.setattr(recovery, "estimate", fake)
    v = recovery.verify_action(ctx, int(e.sensor), "C1", "Estimate", int(e.t_alert), int(e.t_decide))
    assert v["final"] == "Flag" and any(c.startswith("rule 3") and "->" in c for c in v["checks"])


def test_oracle_policy_runs_and_never_suppresses_jams(E):
    feats = pd.read_csv(Path(__file__).resolve().parents[1] / "data/processed/seed0/features.csv.gz",
                        usecols=["episode_id", "split", "label"])
    ids = feats[(feats.split == "test")].groupby("label").head(3).episode_id
    df = oracle_recovery(0, "test", episode_ids=set(ids))
    assert set(df.label) >= {"C1", "C2", "C3", "C4", "C5"}
    assert (df[df.label == "C5"].final == "Keep").all()
    assert df[df.label != "C5"].final.isin(["Estimate", "Flag"]).all()


def test_action_scoring_strict_vs_consistent(E):
    ids = {lab: int(_ep(E, lab).name) for lab in ["C1", "C2"]}
    df = pd.DataFrame([
        {"episode_id": ids["C1"], "pred": "C6", "action_final": "Flag", "estimate": None, "action_checks": []},
        {"episode_id": ids["C2"], "pred": "C2", "action_final": "Ignore", "estimate": None, "action_checks": []},
    ])
    s, _ = score_recovery(df)
    assert s["action_accuracy"] == pytest.approx(0.5)           # Flag is not the right action for a spike
    assert s["action_accuracy_consistent"] == pytest.approx(1.0)  # but it is the intended action after abstaining
    assert s["action_accuracy_answered_only"] == pytest.approx(1.0) and s["n_answered"] == 1
