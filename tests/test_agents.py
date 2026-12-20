"""Agent-loop logic with a scripted (fake) LLM: no API calls."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics.agents import Investigator, VariantConfig, check_claims  # noqa: E402
from forensics.confidence import CLASSES  # noqa: E402
from forensics.data import load_dataset  # noqa: E402
from forensics.faults import build_benchmark  # noqa: E402
from forensics.llm import ScriptedLLM  # noqa: E402
from forensics.recovery import ExclusionRegistry, verify_action  # noqa: E402
from forensics.reference import build_reference  # noqa: E402
from forensics.tools import CausalView, ToolContext, ToolRunner  # noqa: E402


class FixedConf:
    """Stand-in confidence model with fixed output."""
    def __init__(self, top="C2", p=0.95, threshold=0.8):
        self.top, self.p, self.threshold = top, p, threshold

    def from_ledger(self, vals):
        rest = (1 - self.p) / (len(CLASSES) - 1)
        return {c: (self.p if c == self.top else rest) for c in CLASSES}


@pytest.fixture(scope="module")
def env():
    ds = load_dataset()
    Xc, log, clean = build_benchmark(ds.X, ds.net, ds.splits, seed=0)
    ref = build_reference(Xc, ds.timestamps, ds.net, ds.splits["train"])
    r = log[(log.split == "test") & (log.kind == "stuck")].iloc[0]
    ep = SimpleNamespace(episode_id=1, sensor=int(r.sensor), t_alert=int(r.start) + 3,
                         t_decide=int(r.start) + 9, detectors=4)
    ctx = ToolContext(CausalView(Xc, ds.timestamps, ep.t_decide), ds.net, ref)
    return ds, ctx, ep


def test_claim_checker(env):
    _, ctx, ep = env
    runner = ToolRunner(ctx)
    ev = runner.call("flatline", ep.sensor)
    run = ev.values["flat_run_now"]
    n, failed = check_claims([{"evidence": "E1", "field": "flat_run_now", "op": ">=", "value": run}], runner.ledger)
    assert n == 1 and not failed
    n, failed = check_claims([{"evidence": "E1", "field": "flat_run_now", "op": ">", "value": run}], runner.ledger)
    assert failed
    _, failed = check_claims([{"evidence": "E9", "field": "x", "op": ">", "value": 1}], runner.ledger)
    assert failed


def test_adaptive_loop_decides_and_recovers(env):
    _, ctx, ep = env
    run = ToolRunner(ctx).call("flatline", ep.sensor).values["flat_run_now"]
    llm = ScriptedLLM([
        {"action": "request", "agent": "temporal", "question": "is it frozen?"},
        {"tool": "flatline", "reason": "check repeats"},
        {"action": "decide", "label": "C2", "rationale": "frozen",
         "claims": [{"evidence": "E1", "field": "flat_run_now", "op": ">=", "value": run}]},
        {"action": "Ignore", "reason": "frozen sensor"},
    ])
    inv = Investigator(llm, FixedConf("C2"), VariantConfig("adaptive"))
    r = inv.investigate(ep, ctx, "test")
    assert r.pred == "C2" and r.tools_used == ["flatline"] and r.n_llm_calls == 4
    assert r.n_claims == 1 and r.n_claims_failed == 0
    assert r.action_final in ("Ignore", "Flag")


def test_false_claim_leads_to_abstention(env):
    _, ctx, ep = env
    bad = {"evidence": "E1", "field": "flat_run_now", "op": ">", "value": 10_000}
    llm = ScriptedLLM([
        {"action": "request", "agent": "temporal", "question": "?"},
        {"tool": "flatline"},
        {"action": "decide", "label": "C2", "claims": [bad]},
        {"action": "decide", "label": "C2", "claims": [bad]},     # still false after the revision chance
        {"action": "Flag"},
    ])
    r = Investigator(llm, FixedConf("C2"), VariantConfig("adaptive")).investigate(env[2], env[1], "test")
    assert r.pred == "C6" and r.n_claims_failed == 1


def test_low_confidence_abstains(env):
    _, ctx, ep = env
    llm = ScriptedLLM([{"action": "decide", "label": "C2", "claims": []}, {"action": "Flag"}])
    cfg = VariantConfig("fixed", policy="fixed", budget=2, verify=False)
    r = Investigator(llm, FixedConf("C2", p=0.5), cfg).investigate(ep, ctx, "test")
    assert r.tools_used == ["deviation", "neighbour_consensus"] and r.pred == "C6"


def test_budget_is_enforced_in_single_agent(env):
    _, ctx, ep = env
    llm = ScriptedLLM([{"action": "tool", "tool": "deviation"}, {"action": "tool", "tool": "flatline"},
                       {"action": "tool", "tool": "missing"},
                       {"action": "decide", "label": "C2", "claims": []}, {"action": "Keep"}])
    cfg = VariantConfig("single", policy="single", budget=2, gate=False, verify=False)
    r = Investigator(llm, FixedConf(), cfg).investigate(ep, ctx, "test")
    assert r.n_tools == 2 and r.pred == "C2"


def test_rule1_never_hide_traffic_change(env):
    _, ctx, ep = env
    v = verify_action(ctx, ep.sensor, "C5", "Ignore", ep.t_alert, ep.t_decide, ExclusionRegistry())
    assert v["final"] == "Keep" and not v["verified"]


def test_list_reply_does_not_crash():
    """A model that answers with a JSON list (or a bare value) must not crash the graph."""
    from forensics.agents import Investigator
    inv = Investigator.__new__(Investigator)
    inv.cfg, inv.listener = VariantConfig(name="t"), None

    class L:
        def __init__(self, r): self.r = r
        def chat_json(self, m, **k): return self.r

    for reply, want in [([{"action": "decide"}], {"action": "decide"}), ("x", {}), ([], {})]:
        inv.llm = L(reply)
        s = {"n_llm_calls": 0, "transcript": [], "notes": []}
        assert inv._ask(s, [{"role": "user", "content": "q"}]) == want
