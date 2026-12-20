"""Chat page logic: question parsing, case building, live events, decision diagram (no real LLM)."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))
from forensics import config as C  # noqa: E402
from forensics.agents import Investigator, VariantConfig  # noqa: E402
from forensics.chat import make_case, parse_query  # noqa: E402
from forensics.data import load_dataset  # noqa: E402
from forensics.llm import ScriptedLLM  # noqa: E402
from forensics.tools import CausalView, ToolContext  # noqa: E402

D = C.DATA_PROCESSED / "seed0"
pytestmark = pytest.mark.skipif(not (D / "corrupted.npy").exists(), reason="benchmark not built")


@pytest.fixture(scope="module")
def env():
    ds = load_dataset()
    Xc = np.load(D / "corrupted.npy")
    with open(D / "reference.pkl", "rb") as f:
        ref = pickle.load(f)
    with open(D / "confidence.pkl", "rb") as f:
        conf = pickle.load(f)
    return ds, Xc, ref, conf


def test_parse_variants(env):
    ds = env[0]
    ids, ts, day = ds.net.sensor_ids, ds.timestamps, pd.Timestamp("2012-06-05")
    q = parse_query("What is the status of sensor 42 at 10 am?", ids, ts, day)
    assert (q.sensor, q.time) == (42, pd.Timestamp("2012-06-05 10:00"))
    q = parse_query("sensor 7 at 17:33 on 3 May", ids, ts, day)
    assert (q.sensor, q.time) == (7, pd.Timestamp("2012-05-03 17:30"))
    q = parse_query(f"check sensor {ids[5]} at 2pm on 2012-04-10", ids, ts, day)
    assert (q.sensor, q.time) == (5, pd.Timestamp("2012-04-10 14:00"))
    assert parse_query("episode 123", ids, ts, day).episode_id == 123
    assert parse_query("how is sensor 42?", ids, ts, day).problems          # no time
    assert parse_query("sensor 42 at 10 am on 5 Dec", ids, ts, day).problems  # outside the data


def test_chat_run_streams_events_and_builds_diagram(env):
    from ask_page import answer_text, flow_dot
    ds, Xc, ref, conf = env
    t = int(ds.timestamps.get_loc(pd.Timestamp("2012-06-05 10:00")))
    ep, text = make_case(Xc, ds.timestamps, ref, 42, t)
    assert ep.t_decide == t and ep.t_alert <= t and "sensor 42" in text
    llm = ScriptedLLM([
        {"action": "request", "agent": "temporal", "tools": ["deviation", "flatline"], "question": "q"},
        {"action": "decide", "label": "C0", "claims": [{"evidence": "E2", "field": "flat_run_now", "op": ">=",
                                                       "value": 0}], "rationale": "looks normal"},
        {"action": "Keep", "reason": "normal"},
    ])
    inv = Investigator(llm, conf, VariantConfig("adaptive_direct", specialists=False, gate=False))
    events = []
    inv.listener = events.append
    ctx = ToolContext(CausalView(Xc, ds.timestamps, t), ds.net, ref)
    res = inv.investigate(ep, ctx, "2012-06-05 10:00", case=text)
    kinds = [e["type"] for e in events]
    assert kinds.count("tool") == 2 and "verdict" in kinds and kinds[-1] == "safety"
    assert llm.seen[0][1]["content"].startswith(text)          # the chat text replaced the alert text
    dot = flow_dot(events, res, "no alarm")
    assert dot.startswith("digraph") and "Final action" in dot and "flatline" in dot
    assert "Sensor 42" in answer_text(42, "05 Jun 10:00", res, events)
