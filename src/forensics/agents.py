"""The agents (brief s5) as a LangGraph graph (DECISIONS D8, D10).

Agents
  1 Monitoring   - deterministic, see episodes.py (raises the alert the graph starts from)
  2 Temporal     - LLM node; picks which temporal tool to run for the adjudicator's question
  3 Spatial      - LLM node; picks which spatial tool to run
  4 Adjudicator  - LLM node; asks for evidence or proposes a diagnosis with checkable claims
  5 Recovery     - LLM node proposes an action; the safety_check node applies the rules

Variants (same tools, same LLM, same budget; only the decision procedure differs)
  adaptive : adjudicator chooses what to ask; stops when evidence is sufficient   (proposed)
  fixed    : tools run in a fixed order up to the budget, then the adjudicator decides
  single   : one ReAct-style LLM chooses tools and decides on its own

Switches (for H3): gate = evidence-based confidence + abstention; verify = claim checking.

Graph (adaptive):
  START -> adjudicator -(request temporal)-> temporal_agent -> adjudicator
                       -(request spatial)--> spatial_agent  -> adjudicator
                       -(retry with feedback)-> adjudicator
                       -(decided)-> finalize -> recovery -> safety_check -> END
  fixed : START -> fixed_tools -> adjudicator ...   single: START -> single_agent (loop) -> finalize ...
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from typing import Any, TypedDict

import numpy as np
from langgraph.graph import StateGraph, START, END

from .confidence import CLASSES, ConfidenceModel
from .recovery import ExclusionRegistry, verify_action
from .tools import TEMPORAL_TOOLS, SPATIAL_TOOLS, ToolContext, ToolRunner, langchain_tools

LABEL_TEXT = {
    "C0": "normal sensor behaviour (no sensor fault)",
    "C1": "transient spike: one or two isolated abnormal readings, then back to normal",
    "C2": "stuck/frozen sensor: the same value repeated over consecutive readings",
    "C3": "gradual drift: a deviation that grows steadily over hours while neighbours do not drift",
    "C4": "dropout: readings missing (0) at this sensor while the network still reports",
    "C5": "network-consistent traffic change: a real slowdown also seen at connected sensors, "
          "typically appearing at downstream sensors first and spreading upstream",
}
TOOL_TEXT = {
    "deviation": "robust z-score of the last hour vs. the normal speed for this time of day",
    "spike": "Hampel outlier test over 2 h: isolated outliers and whether readings are back to normal",
    "flatline": "how many times the same value has repeated, and how unusual that is for this sensor",
    "missing": "missing readings at this sensor vs. at its neighbours and the whole network",
    "drift": "6-hour trend of the deviation and the neighbours' trend",
    "neighbour_consensus": "whether trusted upstream/downstream neighbours deviate in the same way now",
    "propagation": "whether a slowdown appeared at downstream neighbours earlier and upstream later",
}
FIXED_ORDER = ["deviation", "neighbour_consensus", "flatline", "missing", "spike", "propagation", "drift"]
OPS = {">": np.greater, ">=": np.greater_equal, "<": np.less, "<=": np.less_equal}
DETECTOR_TEXT = {1: "speed far from normal (|z|>=4)", 2: "reading went missing", 4: "same value repeated 4 times"}


@dataclass
class VariantConfig:
    name: str
    policy: str = "adaptive"        # adaptive | fixed | single
    budget: int = 4                 # max tool calls
    gate: bool = True               # evidence-based confidence + abstention
    verify: bool = True             # programmatic claim verification
    specialists: bool = True        # adaptive only: route requests through Temporal/Spatial LLM agents
    max_llm_calls: int = 14
    # accept the LLM's label when it is also the evidence model's top class with at least this
    # probability (two independent judges agree). None = the model's own val threshold (0.86).
    agree_threshold: float | None = 0.75


@dataclass
class EpisodeResult:
    episode_id: int
    variant: str
    sensor: int
    t_decide: int
    pred: str                       # C0..C5, or C6 = abstain
    llm_label: str | None
    confidence: dict
    tools_used: list
    n_tools: int
    n_llm_calls: int
    claims: list
    n_claims: int
    n_claims_failed: int
    action_proposed: str | None
    action_final: str | None
    action_checks: list
    estimate: list | None
    latency_s: float
    notes: list = field(default_factory=list)
    transcript: list = field(default_factory=list)


# ------------------------------------------------------------------------------- claim checking
def check_claims(claims, ledger) -> tuple[int, list]:
    """Each claim: {"evidence": "E2", "field": "flat_run_now", "op": ">=", "value": 6}."""
    by_id = {e.eid: e for e in ledger}
    failed = []
    if not isinstance(claims, list):
        return 0, ["claims missing or not a list"]
    for c in claims:
        try:
            ev = by_id.get(str(c.get("evidence")))
            if ev is None:
                failed.append(f"{c}: cites evidence that does not exist"); continue
            f, op, val = c.get("field"), c.get("op"), c.get("value")
            if f not in ev.values:
                failed.append(f"{c}: field not in {ev.eid}"); continue
            actual = ev.values[f]
            if actual is None or isinstance(actual, (list, dict)):
                failed.append(f"{c}: field has no single numeric value"); continue
            if op == "==":
                ok = bool(actual) == bool(val) if isinstance(actual, bool) else abs(float(actual) - float(val)) <= 1e-6
            elif op == "approx":
                ok = abs(float(actual) - float(val)) <= max(0.5, 0.1 * abs(float(actual)))
            elif op in OPS:
                ok = bool(OPS[op](float(actual), float(val)))
            else:
                failed.append(f"{c}: unknown op"); continue
            if not ok:
                failed.append(f"{c}: actual value is {actual}")
        except (TypeError, ValueError, AttributeError):
            failed.append(f"{c}: malformed claim")
    return len(claims), failed


# ------------------------------------------------------------------------------- prompts
def _labels_block():
    return "\n".join(f"  {k}: {v}" for k, v in LABEL_TEXT.items())


def _tools_block(names):
    return "\n".join(f"  {n}: {TOOL_TEXT[n]}" for n in names)


CLAIM_RULES = (
    'Every decision must include "claims": a list of checkable statements about the evidence, each '
    '{"evidence": "<id like E2>", "field": "<a name listed under fields: for that evidence>", "op": one of '
    '">", ">=", "<", "<=", "==", "approx", "value": <number or true/false>}. Claims are checked '
    "automatically against the tool outputs; a decision with any false claim is rejected. Only use "
    "numbers that appear in the evidence."
)


SIGNATURES = """How each explanation shows up in the evidence (field names in brackets). The numbers are typical
values from past cases; use them as guides, not as hard limits:
  C4 dropout: this sensor had missing readings since the alert [missing.n_missing_1h >= 1] while the network as a
     whole was reporting [missing.frac_network_missing_now low, e.g. < 0.2]. It counts even if data is back now.
  C2 stuck: the same value repeated many times [flatline.longest_flat_run_3h >= 4, typically 10], which is very rare
     for this sensor [flatline.p_run_this_long_train < 0.05]. Normal sensors and drifting sensors almost never
     repeat a value more than 2 times in a row.
  C1 spike: one or two isolated readings with a LARGE jump [spike.max_outlier_run <= 2 and
     spike.max_outlier_dev_mph >= 20], not seen at neighbours. The size of the jump is what matters: real spikes
     are 20-45 mph; jumps below about 15 mph are normal variation (C0). The spike may or may not be back to
     normal yet [spike.back_to_normal_now does not decide it].
  C3 drift: a sustained one-sided offset [deviation.n_abs_z_gt3_1h typically >= 4, |deviation.mean_resid_1h|
     typically >= 5 mph] that changes steadily over hours [|drift.spearman| >= 0.5, drift.r2 >= 0.2] and is not
     shared by neighbours [|drift.slope_minus_neighbours| large, neighbour_consensus.frac_trusted_slow near 0].
     A drift has no repeated values [flatline.longest_flat_run_3h <= 2]; that is how it differs from C2.
  C5 traffic change: a sustained slowdown at this sensor [deviation.n_abs_z_gt3_1h >= 6,
     neighbour_consensus.z_sensor_30min <= -5] that trusted neighbours share
     [neighbour_consensus.frac_trusted_slow >= 0.25, upstream or downstream]. Propagation fields only weakly
     separate C5 from C0; neighbour_consensus is the main evidence.
  C0 normal: none of the fault signatures is present: a brief or small deviation (e.g. 1-2 readings with
     |z| > 3 and a jump below 15 mph), no long repeats, no missing data, and neighbours mostly not slow
     [frac_trusted_slow < 0.15]. Most alerts are C0: do not call a fault without its specific signature."""


def adjudicator_system(budget: int, can_request: bool, fewshot: str) -> str:
    req = (
        'To ask for evidence reply {"action": "request", "agent": "temporal" or "spatial", '
        '"tools": [<one or more tool names of that agent>], "question": "<what you need to know>"}.\n'
        f"Temporal agent tools:\n{_tools_block(TEMPORAL_TOOLS)}\nSpatial agent tools:\n{_tools_block(SPATIAL_TOOLS)}\n"
        f"You may use at most {budget} tools in total. Request the tools that best separate the "
        "explanations that are still plausible; several tools in one request are allowed.\n"
    ) if can_request else "No further evidence can be requested.\n"
    return (
        "You are the Diagnostic Adjudicator in a traffic-sensor forensics system. A monitor raised an "
        "alert on one road sensor (5-minute speed readings, mph). Your job is to explain WHAT CAUSED THE "
        "ALERTED ANOMALY (the period since the alert, up to one hour back), not only whether the sensor "
        f"looks fine at this moment. Possible explanations:\n{_labels_block()}\n\n{SIGNATURES}\n\n"
        "The detectors that fired are a strong first clue (missing reading -> check dropout; repeated value "
        "-> check stuck; far from normal -> spike, drift, traffic change or normal variation).\n\n"
        f"{req}"
        'To decide reply {"action": "decide", "label": "C0".."C5", "claims": [...], "rationale": "<one or two sentences>"}.\n'
        f"{CLAIM_RULES}\n"
        "You also see a calibrated statistical model's probabilities computed from the evidence collected "
        "so far. A diagnosis is accepted only if the evidence supports it with high confidence, so if the "
        "model is unsure, request the evidence that would settle it. If you disagree with the model, you "
        "need a specific signature in the evidence. You never see future readings. Reply with JSON only.\n"
        f"{fewshot}"
    )


def specialist_system(kind: str, tools: list[str]) -> str:
    return (
        f"You are the {kind} analysis agent in a traffic-sensor forensics system. The adjudicator asks you a "
        f"question about one sensor. Choose the single most useful tool to answer it.\nYour tools:\n{_tools_block(tools)}\n"
        'Reply with JSON only: {"tools": ["<name>", ...], "reason": "<short>"} (one or more of your tools). '
        'Do not choose a tool already used.'
    )


def single_system(budget: int) -> str:
    return (
        "You are a traffic-sensor forensics agent. A monitor raised an alert on one road sensor "
        "(5-minute speed readings, mph). Explain WHAT CAUSED THE ALERTED ANOMALY (the period since the "
        f"alert, up to one hour back). Possible explanations:\n{_labels_block()}\n\n{SIGNATURES}\n\n"
        f"Tools:\n{_tools_block(TEMPORAL_TOOLS + SPATIAL_TOOLS)}\n"
        'Think step by step. To run a tool reply {"thought": "<short>", "action": "tool", "tool": "<name>"}. '
        f"You may run at most {budget} tools. "
        'To finish reply {"thought": "<short>", "action": "decide", "label": "C0".."C5", "claims": [...], '
        '"rationale": "<short>"}.\n'
        f"{CLAIM_RULES}\nYou never see future readings. Reply with JSON only."
    )


def recovery_system() -> str:
    return (
        "You are the Recovery agent in a traffic-sensor forensics system. Given a diagnosis of one sensor's "
        "recent data, choose what to do with that data before other systems use it:\n"
        "  Keep: pass the data on unchanged (data is correct, including real traffic changes)\n"
        "  Flag: pass it on with a warning (data may be unreliable, or the diagnosis is uncertain)\n"
        "  Estimate: replace the bad readings with an estimate from healthy neighbours and history\n"
        "  Ignore: stop using this sensor for a while (it is unreliable for a longer period)\n"
        "Never Estimate or Ignore data that shows a real traffic change. "
        'Reply with JSON only: {"action": "Keep"|"Flag"|"Estimate"|"Ignore", "reason": "<short>"}.'
    )


def case_message(ep, now_str: str, detectors: int) -> str:
    det = ", ".join(t for b, t in DETECTOR_TEXT.items() if detectors & b) or "unknown"
    return (f"Alert on sensor {ep.sensor} at {now_str}. Monitor detectors that fired: {det}. "
            f"The alert was raised {(ep.t_decide - ep.t_alert) * 5} minutes ago; you are deciding now.")


# ------------------------------------------------------------------------------- graph state
class State(TypedDict, total=False):
    ep: Any                 # episode row (sensor, t_alert, t_decide, ...)
    ctx: ToolContext
    runner: ToolRunner
    lc_tools: dict          # LangChain tools bound to this episode
    case: str
    n_llm_calls: int
    transcript: list
    notes: list
    feedback: str
    route: str              # next node chosen by the last node
    request: dict           # adjudicator's latest evidence request
    single_msgs: list
    revised: bool
    gate_pushes: int
    label: str | None
    claims: list
    pred: str
    probs: dict
    n_claims: int
    failed: list
    action: str
    safety: dict


class _CallCap(RuntimeError):
    pass


class Investigator:
    """Builds the LangGraph for one variant and runs it per episode."""

    def __init__(self, llm, conf: ConfidenceModel, cfg: VariantConfig, fewshot: str = "",
                 registry: ExclusionRegistry | None = None):
        self.llm, self.conf, self.cfg, self.fewshot = llm, conf, cfg, fewshot
        self.registry = registry or ExclusionRegistry()
        self.graph = self._build().compile()
        self.listener = None            # optional callable(event: dict) for live display (chat UI)

    def _emit(self, **event):
        if self.listener is not None:
            self.listener(event)

    # ---------------------------------------------------------------- helpers
    def _probs(self, runner):
        vals = {e.tool: e.values for e in runner.ledger if e.tool in TOOL_TEXT}
        return self.conf.from_ledger(vals)

    @staticmethod
    def _probs_text(p):
        top = sorted(p.items(), key=lambda kv: -kv[1])[:3]
        return ", ".join(f"{k} {v:.2f}" for k, v in top)

    def _ask(self, s: State, messages, who: str = "adjudicator") -> dict:
        if s["n_llm_calls"] >= self.cfg.max_llm_calls:
            raise _CallCap()
        s["n_llm_calls"] += 1
        out = self.llm.chat_json(messages)
        s["transcript"].append({"request_last": messages[-1]["content"][:2000], "reply": out})
        if isinstance(out, list):           # a JSON array instead of one object: use its first object
            out = next((x for x in out if isinstance(x, dict)), {})
            s["notes"].append("reply was a JSON list")
        out = out if isinstance(out, dict) else {}
        self._emit(type="llm", who=who, prompt=messages[-1]["content"], reply=out)
        return out

    def _tool(self, s: State, name: str):
        used = [e.tool for e in s["runner"].ledger]
        if name not in s["lc_tools"] or name in used:
            s["notes"].append(f"invalid or repeated tool '{name}'")
            return None
        txt = s["lc_tools"][name].invoke({})       # LangChain tool call -> logged in the ledger
        e = s["runner"].ledger[-1]
        self._emit(type="tool", name=name, eid=e.eid, summary=e.summary, values=e.values)
        return txt

    @staticmethod
    def _evidence_text(runner):
        return "\n".join(e.as_prompt() for e in runner.ledger) or "(no evidence yet)"

    # ---------------------------------------------------------------- nodes
    def _threshold(self) -> float:
        t = self.cfg.agree_threshold
        return self.conf.threshold if t is None else t

    def n_fixed_tools(self, s: State) -> State:
        for name in FIXED_ORDER[: self.cfg.budget]:
            self._tool(s, name)
        return s

    def n_adjudicator(self, s: State) -> State:
        cfg, runner = self.cfg, s["runner"]
        can_request = cfg.policy == "adaptive"
        left = cfg.budget - runner.cost
        msgs = [{"role": "system", "content": adjudicator_system(cfg.budget, can_request, self.fewshot)},
                {"role": "user", "content": (
                    f"{s['case']}\nEvidence so far:\n{self._evidence_text(runner)}\n"
                    f"Model probabilities: {self._probs_text(self._probs(runner))}\n"
                    f"Tools left: {left if can_request else 0}.\n{s.get('feedback', '')}")}]
        try:
            out = self._ask(s, msgs)
        except _CallCap:
            s.update(label=None, claims=[], route="finalize")
            s["notes"].append("LLM call cap reached")
            return s
        s["feedback"] = ""
        action = out.get("action")

        if action == "request":
            if not (can_request and left > 0):
                s.update(feedback="No more evidence can be requested. Decide now.", route="adjudicator")
                return s
            agent = out.get("agent")
            if agent not in ("temporal", "spatial"):
                s.update(feedback="Your last request named an unknown agent.", route="adjudicator")
                return s
            used = [e.tool for e in runner.ledger]
            if not [t for t in (TEMPORAL_TOOLS if agent == "temporal" else SPATIAL_TOOLS) if t not in used]:
                s.update(feedback=f"All {agent} tools have already been used.", route="adjudicator")
                return s
            s.update(request=out, route=agent)
            return s


        if action == "decide":
            label, claims = out.get("label"), out.get("claims", [])
            # adaptive + gate: not confident enough yet and budget left -> push for more evidence
            if cfg.gate and can_request and left > 0 and s["gate_pushes"] < 2:
                p = self._probs(runner)
                top = max(p, key=p.get)
                if top != label or p.get(label, 0) < self._threshold():
                    s["gate_pushes"] += 1
                    s.update(feedback=(f"The evidence does not yet support {label} with enough confidence "
                                       f"({p.get(label, 0):.2f}; the model favours {top}). Request evidence that "
                                       "separates the competing explanations, or decide again."),
                             route="adjudicator")
                    return s
            # verify: one chance to correct unsupported claims
            if cfg.verify and not s["revised"]:
                _, failed = check_claims(claims, runner.ledger)
                if failed:
                    s["revised"] = True
                    s.update(feedback="Some claims are not supported by the evidence: " + "; ".join(failed[:3])
                             + ". Correct them or change the decision.", route="adjudicator")
                    return s
            s.update(label=label, claims=claims, route="finalize")
            return s

        s.update(feedback='Reply with {"action": "request", ...} or {"action": "decide", ...}.', route="adjudicator")
        return s

    def _specialist(self, s: State, kind: str) -> State:
        """Temporal/Spatial agent: decides which of its tools answer the adjudicator's request, runs them."""
        runner = s["runner"]
        used = [e.tool for e in runner.ledger]
        options = [t for t in (TEMPORAL_TOOLS if kind == "temporal" else SPATIAL_TOOLS) if t not in used]
        left = self.cfg.budget - runner.cost
        asked = [t for t in (s["request"].get("tools") or []) if t in options]
        if self.cfg.specialists:
            try:
                pick = self._ask(s, [{"role": "system", "content": specialist_system(kind, options)},
                                     {"role": "user", "content": f"Sensor {s['ep'].sensor}. Question: "
                                      f"{s['request'].get('question', '')}\nAdjudicator suggested: {asked or 'nothing'}\n"
                                      f"Already used: {used or 'none'}. You may run at most {left} tool(s)."}], who=kind)
                chosen = pick.get("tools") or ([pick["tool"]] if pick.get("tool") else [])
                chosen = [t for t in chosen if t in options]
            except _CallCap:
                s["notes"].append("LLM call cap reached")
                chosen = asked
        else:
            chosen = asked
        if not chosen:
            chosen = options[:1]
            s["notes"].append(f"{kind} agent: no valid tool named; used {chosen[0]}")
        for t in list(dict.fromkeys(chosen))[:left]:
            self._tool(s, t)
        return s

    def n_temporal(self, s: State) -> State:
        return self._specialist(s, "temporal")

    def n_spatial(self, s: State) -> State:
        return self._specialist(s, "spatial")

    def n_single(self, s: State) -> State:
        cfg, runner = self.cfg, s["runner"]
        msgs = s["single_msgs"]
        try:
            out = self._ask(s, msgs, who="single")
        except _CallCap:
            s.update(label=None, claims=[], route="finalize")
            return s
        msgs.append({"role": "assistant", "content": json.dumps(out)})
        if out.get("action") == "tool":
            if runner.cost >= cfg.budget:
                msgs.append({"role": "user", "content": "Tool budget used up. Decide now."})
            else:
                txt = self._tool(s, out.get("tool"))
                msgs.append({"role": "user", "content": txt or "Invalid or repeated tool. Choose another tool or decide."})
            s["route"] = "single_agent"
        elif out.get("action") == "decide":
            s.update(label=out.get("label"), claims=out.get("claims", []), route="finalize")
        else:
            msgs.append({"role": "user", "content": "Reply with a tool action or a decision."})
            s["route"] = "single_agent"
        return s

    def n_finalize(self, s: State) -> State:
        """Evidence verification + evidence-based confidence gate -> final diagnosis or abstention (C6)."""
        cfg, runner = self.cfg, s["runner"]
        label, claims = s.get("label"), s.get("claims", [])
        probs = self._probs(runner)
        n_claims, failed = 0, []
        if label is not None:
            if cfg.verify:
                n_claims, failed = check_claims(claims, runner.ledger)
            else:
                n_claims = len(claims) if isinstance(claims, list) else 0
        pred = label if label in CLASSES else "C6"
        if cfg.verify and (failed or n_claims == 0):
            pred = "C6"
            s["notes"].append("abstain: unsupported or missing claims")
        if cfg.gate and pred != "C6":
            top = max(probs, key=probs.get)
            if top != pred or probs[pred] < self._threshold():
                s["notes"].append(f"abstain: evidence confidence {probs.get(pred, 0):.2f} for {pred}, "
                                  f"model top {top} (threshold {self._threshold()})")
                pred = "C6"
        s.update(pred=pred, probs=probs, n_claims=n_claims, failed=failed)
        self._emit(type="verdict", label=label, pred=pred, probs=probs, claims=claims, failed=failed,
                   n_claims=n_claims, notes=list(s["notes"]), threshold=self._threshold())
        return s

    def n_recovery(self, s: State) -> State:
        pred = s["pred"]
        diag = "uncertain (the system abstained)" if pred == "C6" else f"{pred}: {LABEL_TEXT[pred]}"
        prompt = (f"{s['case']}\nDiagnosis: {diag}\nEvidence:\n{self._evidence_text(s['runner'])}\n"
                  f"Model probabilities: {self._probs_text(s['probs'])}")
        try:
            out = self._ask(s, [{"role": "system", "content": recovery_system()},
                                {"role": "user", "content": prompt}], who="recovery")
            s["action"] = str(out.get("action", "Flag"))
        except _CallCap:
            s["action"] = "Flag"
            s["notes"].append("LLM call cap reached before recovery; defaulted to Flag")
        return s

    def n_safety(self, s: State) -> State:
        ep = s["ep"]
        s["safety"] = verify_action(s["ctx"], int(ep.sensor), s["pred"], s["action"],
                                    int(ep.t_alert), int(ep.t_decide), self.registry)
        self._emit(type="safety", **s["safety"])
        return s

    # ---------------------------------------------------------------- graph
    def _build(self) -> StateGraph:
        g = StateGraph(State)
        g.add_node("adjudicator", self.n_adjudicator)
        g.add_node("temporal_agent", self.n_temporal)
        g.add_node("spatial_agent", self.n_spatial)
        g.add_node("fixed_tools", self.n_fixed_tools)
        g.add_node("single_agent", self.n_single)
        g.add_node("finalize", self.n_finalize)
        g.add_node("recovery", self.n_recovery)
        g.add_node("safety_check", self.n_safety)

        entry = {"adaptive": "adjudicator", "fixed": "fixed_tools", "single": "single_agent"}[self.cfg.policy]
        g.add_edge(START, entry)
        g.add_edge("fixed_tools", "adjudicator")
        g.add_conditional_edges("adjudicator", lambda s: s["route"],
                                {"temporal": "temporal_agent", "spatial": "spatial_agent",
                                 "adjudicator": "adjudicator", "finalize": "finalize"})
        g.add_edge("temporal_agent", "adjudicator")
        g.add_edge("spatial_agent", "adjudicator")
        g.add_conditional_edges("single_agent", lambda s: s["route"],
                                {"single_agent": "single_agent", "finalize": "finalize"})
        g.add_edge("finalize", "recovery")
        g.add_edge("recovery", "safety_check")
        g.add_edge("safety_check", END)
        return g

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()

    # ---------------------------------------------------------------- run one episode
    def investigate(self, ep, ctx: ToolContext, now_str: str, case: str | None = None) -> EpisodeResult:
        """case: optional replacement for the alert text (the chat page describes a user question)."""
        t0 = time.time()
        runner = ToolRunner(ctx)
        case = case or case_message(ep, now_str, int(getattr(ep, "detectors", 0)))
        init: State = {
            "ep": ep, "ctx": ctx, "runner": runner, "lc_tools": langchain_tools(runner, int(ep.sensor)),
            "case": case, "n_llm_calls": 0, "transcript": [], "notes": [], "feedback": "",
            "revised": False, "gate_pushes": 0, "label": None, "claims": [],
            "single_msgs": [{"role": "system", "content": single_system(self.cfg.budget)},
                            {"role": "user", "content": case}],
        }
        s = self.graph.invoke(init, {"recursion_limit": 4 * self.cfg.max_llm_calls + 10})
        v = s["safety"]
        claims = s.get("claims", [])
        return EpisodeResult(
            episode_id=int(ep.episode_id), variant=self.cfg.name, sensor=int(ep.sensor),
            t_decide=int(ep.t_decide), pred=s["pred"], llm_label=s.get("label"), confidence=s["probs"],
            tools_used=[e.tool for e in runner.ledger], n_tools=runner.cost, n_llm_calls=s["n_llm_calls"],
            claims=claims if isinstance(claims, list) else [], n_claims=s["n_claims"],
            n_claims_failed=len(s["failed"]), action_proposed=s["action"], action_final=v["final"],
            action_checks=v["checks"], estimate=v["estimate"], latency_s=round(time.time() - t0, 2),
            notes=s["notes"] + s["failed"], transcript=s["transcript"])


def result_to_dict(r: EpisodeResult) -> dict:
    return asdict(r)
