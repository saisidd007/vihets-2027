import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics.data import load_dataset  # noqa: E402
from forensics.faults import build_benchmark  # noqa: E402
from forensics.reference import build_reference  # noqa: E402
from forensics.tools import (CausalView, ToolContext, ToolRunner, TOOLS,  # noqa: E402
                             feature_vector)
from forensics.episodes import build_episodes, label_episodes  # noqa: E402


@pytest.fixture(scope="module")
def setup():
    ds = load_dataset()
    Xc, log, clean = build_benchmark(ds.X, ds.net, ds.splits, seed=0)
    ref = build_reference(Xc, ds.timestamps, ds.net, ds.splits["train"])
    lo, hi = ds.splits["test"]
    ep = label_episodes(build_episodes(Xc, ds.timestamps, ref, "test", lo, hi), log, clean)
    return ds, Xc, log, ref, ep


def _sample(ep, n=40, seed=0):
    keep = ep[ep.label != "EXCLUDED"]
    return keep.groupby("label", group_keys=False).apply(
        lambda g: g.sample(min(len(g), n // 6 + 1), random_state=seed))


def test_view_refuses_future(setup):
    ds, Xc, *_ = setup
    v = CausalView(Xc, ds.timestamps, now=1000)
    idx, _ = v.window(0, 50)
    assert idx.max() == 1000
    with pytest.raises(PermissionError):
        v.at(1001, 0)


def test_tools_ignore_future_data(setup):
    """Scrambling everything after `now` must not change any tool output."""
    ds, Xc, _, ref, ep = setup
    rng = np.random.default_rng(1)
    for r in _sample(ep).itertuples():
        now = r.t_decide
        a = feature_vector(ToolContext(CausalView(Xc, ds.timestamps, now), ds.net, ref), r.sensor)
        X2 = Xc.copy()
        X2[now + 1:] = rng.uniform(0, 70, size=X2[now + 1:].shape)
        b = feature_vector(ToolContext(CausalView(X2, ds.timestamps, now), ds.net, ref), r.sensor)
        assert a.keys() == b.keys()
        for k in a:
            assert (np.isnan(a[k]) and np.isnan(b[k])) or a[k] == b[k], k


def test_every_tool_runs_and_is_logged(setup):
    ds, Xc, _, ref, ep = setup
    r = _sample(ep).iloc[0]
    runner = ToolRunner(ToolContext(CausalView(Xc, ds.timestamps, int(r.t_decide)), ds.net, ref))
    for name in TOOLS:
        ev = runner.call(name, int(r.sensor))
        assert ev.summary and isinstance(ev.values, dict)
    assert [e.eid for e in runner.ledger] == [f"E{k}" for k in range(1, len(TOOLS) + 1)]
    assert runner.cost == len(TOOLS)


def test_episode_detectors_never_after_decision(setup):
    ds, Xc, _, ref, ep = setup
    assert (ep.t_decide > ep.t_alert).all()
    assert set(ep.label) <= {"C1", "C2", "C3", "C4", "C5", "NOFAULT", "EXCLUDED"}
