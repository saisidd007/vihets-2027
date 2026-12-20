"""Chat with the forensics agent (Claude-style UI).

Run on its own:   streamlit run app/chat_app.py
or as the "Ask" page of the dashboard.

Type e.g. "What is the status of sensor 42 at 10 am on 5 June?". The same agent that is evaluated in
the experiments investigates that sensor at that moment (seeing only the past). Its steps stream into
a collapsible "thinking" block; the answer is followed by the decision path, the speed chart (with the
estimate if one was made) and a map of the neighbours.
"""
from __future__ import annotations

import html
import json
import pickle
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from forensics import config as C
from forensics.agents import LABEL_TEXT, TOOL_TEXT, Investigator, VariantConfig
from forensics.chat import make_case, parse_query, truth_for
from forensics.llm import DailyLimitReached, LLMError, make_llm
from forensics.recovery import ExclusionRegistry
from forensics.tools import CausalView, ToolContext

NAME = {**{k: v.split(":")[0] for k, v in LABEL_TEXT.items()}, "C6": "I don't know"}
SHORT = {"C0": "Normal", "C1": "Spike", "C2": "Stuck sensor", "C3": "Drift", "C4": "Dropout",
         "C5": "Real traffic change", "C6": "Not sure"}
ACTION_TEXT = {"Keep": "keep the readings as they are", "Flag": "keep the readings but mark them as doubtful",
               "Estimate": "replace the readings with an estimate from trusted neighbours",
               "Ignore": "leave this sensor out for now"}
WHO = {"adjudicator": "Adjudicator", "temporal": "Temporal agent", "spatial": "Spatial agent",
       "single": "Agent", "recovery": "Recovery agent"}

# ------------------------------------------------------------------ look and feel
ACCENT, BG, SURFACE, LINE, TEXT, MUTED = "#d97757", "#262624", "#30302e", "#3e3e3a", "#ece9e1", "#a3a099"

CSS = f"""
<style>
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {{display: none !important;}}
[data-testid="stHeader"] {{background: transparent; height: 0;}}
[data-testid="stAppViewContainer"], [data-testid="stBottom"] > div {{background: {BG};}}
.block-container {{max-width: 780px !important; padding-top: 2.2rem; padding-bottom: 7rem;}}
[data-testid="stBottomBlockContainer"] {{max-width: 780px !important; padding-bottom: 1.4rem;}}
html, body, [class*="css"] {{color: {TEXT};}}

/* input box */
[data-testid="stChatInput"] {{background: {SURFACE}; border: 1px solid {LINE}; border-radius: 18px;
  box-shadow: 0 4px 20px rgba(0,0,0,.25);}}
[data-testid="stChatInput"] textarea {{font-size: 1rem; color: {TEXT};}}
[data-testid="stChatInputSubmitButton"] svg {{fill: {ACCENT};}}

/* messages */
[data-testid="stChatMessage"] {{background: transparent; padding: .2rem 0; gap: .75rem;}}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {{flex-direction: row-reverse;}}
[data-testid="chatAvatarIcon-user"] {{display: none;}}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stChatMessageContent"] {{
  background: #1d1c1a; border: 1px solid {LINE}; border-radius: 16px; padding: .55rem 1rem;
  max-width: 80%; flex-grow: 0; margin-left: auto;}}
[data-testid="chatAvatarIcon-assistant"] {{background: transparent !important;}}
[data-testid="chatAvatarIcon-assistant"] svg {{display: none;}}
[data-testid="chatAvatarIcon-assistant"]::after {{content: "✳"; color: {ACCENT}; font-size: 1.45rem; line-height: 1;}}

/* thinking block */
[data-testid="stChatMessage"] [data-testid="stExpander"] details {{border: none; background: transparent;}}
[data-testid="stChatMessage"] [data-testid="stExpander"] summary {{padding: .2rem 0; color: {MUTED};
  font-size: .9rem;}}
[data-testid="stChatMessage"] [data-testid="stExpanderDetails"] {{border-left: 2px solid {LINE};
  margin-left: .45rem; padding: .2rem 0 .2rem 1rem;}}
.step {{color: {MUTED}; font-size: .88rem; margin: .15rem 0 .45rem 0; line-height: 1.45;}}
.step b {{color: {TEXT}; font-weight: 600;}}
.step q {{color: {TEXT}; font-style: italic;}}
.pill {{display: inline-block; background: {SURFACE}; border: 1px solid {LINE}; border-radius: 8px;
  padding: 0 .45rem; margin: 0 .15rem; font-family: ui-monospace, Menlo, Consolas, monospace;
  font-size: .8rem; color: {TEXT};}}
.ok {{color: #8fbf8f;}} .bad {{color: #e08a7a;}}

/* answer */
.chips {{display: flex; gap: .5rem; flex-wrap: wrap; margin: .6rem 0 .3rem 0;}}
.chip {{background: {SURFACE}; border: 1px solid {LINE}; border-radius: 12px; padding: .45rem .8rem;}}
.chip .k {{display: block; color: {MUTED}; font-size: .72rem; text-transform: uppercase; letter-spacing: .04em;}}
.chip .v {{font-weight: 600; font-size: .95rem;}}
.chip.hl {{border-color: {ACCENT};}}
.meta {{color: {MUTED}; font-size: .78rem; margin-top: .2rem;}}

/* greeting + suggestions */
.hello {{text-align: center; margin: 14vh 0 1.6rem 0;}}
.hello .star {{color: {ACCENT}; font-size: 2.3rem; vertical-align: -0.2rem; margin-right: .5rem;}}
.hello h1 {{font-family: Georgia, "Times New Roman", serif; font-weight: 400; font-size: 2.3rem;
  color: {TEXT}; display: inline; letter-spacing: -.01em;}}
.hello p {{color: {MUTED}; margin-top: .7rem; font-size: .95rem;}}
div[data-testid="stButton"] button {{background: {SURFACE}; border: 1px solid {LINE}; border-radius: 12px;
  color: {MUTED}; font-size: .86rem; text-align: left; padding: .55rem .8rem; width: 100%;}}
div[data-testid="stButton"] button:hover {{border-color: {ACCENT}; color: {TEXT};}}

/* tabs */
[data-testid="stTabs"] button {{font-size: .85rem; color: {MUTED};}}
[data-testid="stTabs"] button[aria-selected="true"] {{color: {TEXT};}}
</style>
"""


# ------------------------------------------------------------------ resources
@st.cache_resource
def _agent(seed: int):
    d = C.DATA_PROCESSED / f"seed{seed}"
    with open(d / "confidence.pkl", "rb") as f:
        conf = pickle.load(f)
    fewshot = (d / "fewshot.txt").read_text(encoding="utf-8")
    llm = make_llm()
    cfg = VariantConfig(name="adaptive_direct", budget=4, specialists=False)
    return Investigator(llm, conf, cfg, fewshot=fewshot), llm


@st.cache_data
def _locations():
    p = C.DATA_RAW / "graph_sensor_locations.csv"
    return pd.read_csv(p) if p.exists() else None


def _e(x) -> str:
    return html.escape(str(x))


# ------------------------------------------------------------------ live steps
def step_html(ev: dict) -> str | None:
    t = ev["type"]
    if t == "llm":
        r, who = ev["reply"], WHO.get(ev["who"], ev["who"])
        a = r.get("action")
        if ev["who"] == "recovery":
            return f"🩹 <b>{who}</b> proposes <b>{_e(r.get('action', '?'))}</b>: {_e(r.get('reason', ''))}"
        if a == "request":
            tools = "".join(f"<span class='pill'>{_e(x)}</span>" for x in (r.get("tools") or []))
            return (f"🧠 <b>{who}</b> asks the {_e(r.get('agent', '?'))} agent for {tools}<br>"
                    f"<q>{_e(r.get('question', ''))}</q>")
        if a == "decide":
            claims = ", ".join(f"{_e(c.get('evidence'))}.{_e(c.get('field'))} {_e(c.get('op'))} {_e(c.get('value'))}"
                               for c in r.get("claims") or [] if isinstance(c, dict))
            lab = r.get("label")
            return (f"🧠 <b>{who}</b> proposes <b>{_e(lab)} · {_e(SHORT.get(lab, ''))}</b><br>"
                    f"<q>{_e(r.get('rationale', ''))}</q>" + (f"<br>claims: {claims}" if claims else ""))
        if "tools" in r:
            return f"<b>{who}</b> runs " + "".join(f"<span class='pill'>{_e(x)}</span>" for x in r["tools"])
        return f"<b>{who}</b>: {_e(json.dumps(r)[:200])}"
    if t == "tool":
        return f"⚙️ <span class='pill'>{_e(ev['eid'])} {_e(ev['name'])}</span> {_e(ev['summary'])}"
    if t == "verdict":
        n, bad = ev["n_claims"], len(ev["failed"])
        p = ev["probs"]
        top = max(p, key=p.get)
        out = []
        if ev["label"] is not None:
            mark = "<span class='ok'>✓</span>" if n and not bad else "<span class='bad'>✗</span>"
            out.append(f"🔍 <b>Claim check</b> {mark} {n - bad}/{n} claims true in the data"
                       + "".join(f"<br><span class='bad'>✗ {_e(f)}</span>" for f in ev["failed"]))
        agree = ev["pred"] != "C6"
        out.append(f"📊 <b>Confidence check</b> {'<span class=ok>✓</span>' if agree else '<span class=bad>✗</span>'} "
                   f"evidence model says {top} ({p[top]:.0%}); the agent said {_e(ev['label'])}; "
                   f"needs agreement at ≥ {ev['threshold']:.0%}")
        return "<br>".join(out)
    if t == "safety":
        checks = "".join(f"<br>· {_e(c)}" for c in ev["checks"])
        return f"🛡️ <b>Safety rules</b>: {_e(ev['proposed'])} → <b>{_e(ev['final'])}</b>{checks}"
    return None


def render_step(ev, box):
    h = step_html(ev)
    if h:
        box.markdown(f"<div class='step'>{h}</div>", unsafe_allow_html=True)


# ------------------------------------------------------------------ answer
def answer_html(sensor, when, res, events) -> str:
    decide = [e["reply"] for e in events if e["type"] == "llm" and e["reply"].get("action") == "decide"]
    why = decide[-1].get("rationale", "") if decide else ""
    p, pred = res.confidence, res.pred
    if pred == "C6":
        top = max(p, key=p.get)
        text = (f"I'm **not sure** what happened at sensor {sensor} around {when}. My reading was "
                f"*{SHORT.get(res.llm_label, res.llm_label)}*, but the evidence model favours "
                f"*{SHORT[top]}* ({p[top]:.0%}), so I won't commit to either. The safest choice is to "
                f"{ACTION_TEXT.get(res.action_final, res.action_final)}.")
    else:
        text = (f"Sensor {sensor} at {when}: **{SHORT[pred].lower()}** ({pred}). {why}\n\n"
                f"Recommended action: **{res.action_final}**. I'd {ACTION_TEXT.get(res.action_final, '')}.")
        if res.estimate:
            text += f" The estimated speed is about **{np.mean(res.estimate):.0f} mph** over the affected period."
    conf = "–" if pred == "C6" else f"{p[pred]:.0%}"
    chips = (f"<div class='chips'><div class='chip hl'><span class='k'>Diagnosis</span><span class='v'>"
             f"{_e(SHORT[pred])}</span></div><div class='chip'><span class='k'>Confidence</span>"
             f"<span class='v'>{conf}</span></div><div class='chip'><span class='k'>Claims verified</span>"
             f"<span class='v'>{res.n_claims - res.n_claims_failed}/{res.n_claims}</span></div>"
             f"<div class='chip'><span class='k'>Action</span><span class='v'>{_e(res.action_final)}</span></div></div>")
    meta = (f"<div class='meta'>{res.n_tools} tools · {res.n_llm_calls} model calls · "
            f"{res.latency_s:.0f} s · data up to {when} only</div>")
    return text, chips + meta


def answer_text(sensor, when, res, events) -> str:     # plain version (tests, logs)
    text, _ = answer_html(sensor, when, res, events)
    return text


def flow_dot(events, res, flags_text) -> str:
    """The path this decision actually took, as a Graphviz diagram (dark theme)."""
    base, llm, tool, good, bad, fin = "#30302e", "#3d3527", "#283a2f", "#2c4433", "#4a2d2a", "#3a2e28"
    L = [f'digraph G {{ rankdir=TB; bgcolor="transparent"; nodesep=0.35; ranksep=0.32;'
         f'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, fontcolor="{TEXT}", '
         f'fillcolor="{base}", color="{LINE}"]; edge [color="#77756f", arrowsize=0.7];']
    q = lambda s: html.escape(str(s)).replace('"', "'")  # noqa: E731
    L.append(f'n0 [label="Question\\n{q(flags_text)}"];')
    prev, k, rnd, agent = "n0", 1, 0, None

    def node(label, fill, extra=""):
        nonlocal prev, k
        L.append(f'n{k} [label="{label}", fillcolor="{fill}" {extra}];')
        L.append(f"{prev} -> n{k};")
        prev, k = f"n{k}", k + 1

    for ev in events:
        if ev["type"] == "llm" and ev["who"] == "adjudicator":
            r = ev["reply"]
            rnd += 1
            if r.get("action") == "request":
                agent = r.get("agent")
                node(f"Adjudicator · round {rnd}\\nasks {q(agent)} agent", llm)
            elif r.get("action") == "decide":
                node(f"Adjudicator · round {rnd}\\nproposes {q(r.get('label'))} {q(SHORT.get(r.get('label'), ''))}", llm)
            else:
                node(f"Adjudicator · round {rnd}", llm)
        elif ev["type"] == "tool":
            a = agent or ("spatial" if ev["name"] in ("neighbour_consensus", "propagation") else "temporal")
            L.append(f'n{k} [label="{q(ev["eid"])} {q(ev["name"])}\\n{a} tool", shape=note, fillcolor="{tool}"];')
            L.append(f"{prev} -> n{k} [style=dashed];")
            k += 1
        elif ev["type"] == "verdict":
            ok = ev["n_claims"] and not ev["failed"]
            node(f"Claim check\\n{ev['n_claims'] - len(ev['failed'])}/{ev['n_claims']} true", good if ok else bad)
            p = ev["probs"]
            top = max(p, key=p.get)
            node(f"Confidence check\\nmodel {top} {p[top]:.2f} · need ≥ {ev['threshold']:.2f}",
                 good if ev["pred"] != "C6" else bad, ", shape=diamond")
            node(f"Diagnosis\\n{ev['pred']} {q(SHORT.get(ev['pred'], ''))}", fin, f', color="{ACCENT}", penwidth=2')
        elif ev["type"] == "llm" and ev["who"] == "recovery":
            node(f"Recovery agent\\nproposes {q(ev['reply'].get('action', '?'))}", llm)
        elif ev["type"] == "safety":
            node(f"Safety rules\\n{len(ev['checks'])} check(s)", good if ev["verified"] else llm, ", shape=diamond")
            node(f"Final action\\n{q(ev['final'])}", fin, f', color="{ACCENT}", penwidth=2')
    L.append("}")
    return "\n".join(L)


def _dark(fig, h):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=h, margin=dict(l=10, r=10, t=20, b=10), font=dict(color=TEXT),
                      legend=dict(orientation="h", y=-0.22, font=dict(size=11)))
    fig.update_xaxes(gridcolor="#3a3a37")
    fig.update_yaxes(gridcolor="#3a3a37")
    return fig


def speed_fig(ds, Xc, ref, log, sensor, t_alert, t, estimate, neighbours, show_truth):
    a = max(t - 6 * 12, 0)
    idx = np.arange(a, t + 1)
    ts = ds.timestamps[idx]
    exp, _ = ref.expected(ds.timestamps, idx, sensor)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts, y=exp, name="normal for this time", line=dict(color="#8a877f", dash="dot")))
    for j in neighbours[:6]:
        yj = Xc[idx, j].astype(float)
        fig.add_trace(go.Scatter(x=ts, y=np.where(yj <= 0, np.nan, yj), name=f"neighbour {j}",
                                 line=dict(width=1), opacity=0.35))
    if show_truth:
        fig.add_trace(go.Scatter(x=ts, y=ds.X[idx, sensor], name="original (benchmark truth)",
                                 line=dict(color="#7fb8a4", width=1.5, dash="dash")))
        for r in log[(log.sensor == sensor) & (log.end >= a) & (log.start <= t)].itertuples():
            fig.add_vrect(x0=ds.timestamps[r.start], x1=ds.timestamps[min(r.end, t)], fillcolor=ACCENT,
                          opacity=0.12, line_width=0, annotation_text=f"injected {r.kind}")
    y = Xc[idx, sensor].astype(float)
    fig.add_trace(go.Scatter(x=ts, y=np.where(y <= 0, np.nan, y), name=f"sensor {sensor}",
                             line=dict(color="#e8e4da", width=2.5)))
    miss = ts[Xc[idx, sensor] <= 0]
    if len(miss):
        fig.add_trace(go.Scatter(x=miss, y=np.full(len(miss), 2.0), mode="markers", name="missing",
                                 marker=dict(color="#e08a7a", symbol="x", size=7)))
    if estimate:
        te = ds.timestamps[np.arange(t_alert, t_alert + len(estimate))]
        fig.add_trace(go.Scatter(x=te, y=estimate, name="estimate", line=dict(color=ACCENT, width=3)))
    fig.add_vline(x=ds.timestamps[t_alert], line_color=ACCENT, line_dash="dot")
    fig.add_vline(x=ds.timestamps[t], line_color="#e8e4da", line_width=1)
    fig.update_yaxes(title="speed (mph)")
    return _dark(fig, 340)


def map_fig(ds, Xc, ref, sensor, t):
    loc = _locations()
    if loc is None:
        return None
    net = ds.net
    up, down = sorted(net.upstream(sensor).tolist()), sorted(net.downstream(sensor).tolist())
    exp = np.array([ref.expected(ds.timestamps, np.array([t]), j)[0][0] for j in range(net.n)])
    ratio = np.where(Xc[t] > 0, Xc[t] / np.maximum(exp, 1), np.nan)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=loc.longitude, y=loc.latitude, mode="markers", name="other sensors",
                             marker=dict(color="#4a4945", size=5), hoverinfo="skip"))
    for group, sym, name in [(up, "triangle-up", "upstream"), (down, "triangle-down", "downstream")]:
        if group:
            fig.add_trace(go.Scatter(
                x=loc.longitude[group], y=loc.latitude[group], mode="markers", name=name,
                marker=dict(symbol=sym, size=13, color=ratio[group], cmin=0.3, cmax=1.1, colorscale="RdYlGn",
                            line=dict(color="#1d1c1a", width=1),
                            colorbar=dict(title="speed / normal", x=1.02) if name == "upstream" else None),
                text=[f"sensor {j}: {Xc[t, j]:.0f} mph (normal {exp[j]:.0f})" for j in group], hoverinfo="text"))
    fig.add_trace(go.Scatter(x=[loc.longitude[sensor]], y=[loc.latitude[sensor]], mode="markers+text",
                             name=f"sensor {sensor}", text=[f"  {sensor}"], textposition="middle right",
                             marker=dict(symbol="star", size=20, color=ACCENT)))
    nb = up + down
    if nb:
        xs, ys = loc.longitude[nb + [sensor]], loc.latitude[nb + [sensor]]
        fig.update_xaxes(range=[xs.min() - .01, xs.max() + .01])
        fig.update_yaxes(range=[ys.min() - .01, ys.max() + .01], scaleanchor="x")
    return _dark(fig, 400)


def show_result(item, ds, Xc, ref, log, show_truth):
    res, events = item["result"], item["events"]
    with st.expander(item["thought"], expanded=False):
        for ev in events:
            render_step(ev, st)
    text, chips = item["answer"]
    st.markdown(text)
    st.markdown(chips, unsafe_allow_html=True)
    tabs = st.tabs(["Decision path", "Speed", "Neighbours", "Evidence"])
    with tabs[0]:
        st.graphviz_chart(flow_dot(events, res, item["flags_text"]), use_container_width=True)
    with tabs[1]:
        nb = sorted(set(ds.net.neighbours(res.sensor).tolist()))
        st.plotly_chart(speed_fig(ds, Xc, ref, log, res.sensor, item["t_alert"], res.t_decide, res.estimate,
                                  nb, show_truth), use_container_width=True, key=f"sp{item['id']}")
        st.caption("The chart ends at the moment you asked about: the agent never sees later data.")
    with tabs[2]:
        fig = map_fig(ds, Xc, ref, res.sensor, res.t_decide)
        if fig is not None:
            st.plotly_chart(fig, use_container_width=True, key=f"mp{item['id']}")
            st.caption("▲ upstream and ▼ downstream neighbours, coloured by speed relative to normal.")
    with tabs[3]:
        rows = [{"id": e["eid"], "tool": e["name"], "result": e["summary"]} for e in events if e["type"] == "tool"]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        p = res.confidence
        st.bar_chart(pd.Series({f"{k} {SHORT[k]}": v for k, v in p.items()}), color=ACCENT)
    if show_truth and item["truth"] is not None:
        tr = item["truth"]
        st.caption("Benchmark answer log (the agent never sees it): " +
                   (", ".join(f"{r['kind']} ({r['label']})" for r in tr) if tr else "nothing injected here"))


# ------------------------------------------------------------------ page
def page(ds, Xc, ref, log, EP, seed: int = 0):
    st.markdown(CSS, unsafe_allow_html=True)
    ts = ds.timestamps
    st.session_state.setdefault("chat", [])
    st.session_state.setdefault("default_day", pd.Timestamp("2012-06-05").date())
    st.session_state.setdefault("show_truth", False)
    inv, llm = _agent(seed)

    _, right = st.columns([6, 1])
    with right.popover("⚙", use_container_width=True):
        st.session_state.default_day = st.date_input("Day if none is given", value=st.session_state.default_day,
                                                     min_value=ts[0].date(), max_value=ts[-1].date())
        st.session_state.show_truth = st.toggle("Show benchmark truth", value=st.session_state.show_truth,
                                                help="Original data and injected faults. The agent never sees these.")
        if st.button("New chat"):
            st.session_state.chat = []
            st.rerun()
        st.caption(f"Model: {llm.model} · up to 4 tools per question")
    show_truth = st.session_state.show_truth

    if not st.session_state.chat:
        st.markdown("<div class='hello'><span class='star'>✳</span><h1>Which sensor should I look into?</h1>"
                    "<p>Ask about any of the 207 Los Angeles road sensors at any time between 1 March and "
                    "27 June 2012.<br>I only use the data up to that moment.</p></div>", unsafe_allow_html=True)
        val = EP[(EP.split == "val") & (EP.label.isin(["C1", "C2", "C3", "C4", "C5"]))]
        ex = val.groupby("label").head(1).head(4)
        cols = st.columns(2)
        for i, r in enumerate(ex.itertuples()):
            when = ts[r.t_decide]
            q = f"What is the status of sensor {r.sensor} at {when:%H:%M} on {when.day} {when:%B}?"
            if cols[i % 2].button(f"Sensor {r.sensor} · {ts[r.t_decide]:%d %b, %H:%M}", key=f"ex{r.episode_id}"):
                st.session_state.pending = q
                st.rerun()

    for item in st.session_state.chat:
        with st.chat_message(item["role"]):
            if item.get("result") is None:
                st.markdown(item["text"])
            else:
                show_result(item, ds, Xc, ref, log, show_truth)

    prompt = st.chat_input("Ask about a sensor, e.g. “status of sensor 42 at 10 am on 5 June”")
    prompt = prompt or st.session_state.pop("pending", None)
    if not prompt:
        return
    st.session_state.chat.append({"role": "user", "text": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        q = parse_query(prompt, ds.net.sensor_ids, ts, pd.Timestamp(st.session_state.default_day))
        if q.episode_id is not None:
            if q.episode_id not in EP.episode_id.values:
                q.problems = [f"episode {q.episode_id} is not in the benchmark"]
            else:
                r = EP.set_index("episode_id").loc[q.episode_id]
                q.sensor, q.time = int(r.sensor), ts[int(r.t_decide)]
        if q.problems:
            msg = "I need a little more to go on: " + "; ".join(q.problems) + "."
            st.markdown(msg)
            st.session_state.chat.append({"role": "assistant", "text": msg})
            return
        t = int(ts.get_loc(q.time))
        ep, case_text = make_case(Xc, ts, ref, q.sensor, t)
        flags = case_text.split(". ")[1] if ". " in case_text else ""
        ctx = ToolContext(CausalView(Xc, ts, t), ds.net, ref)
        events, t0 = [], time.time()
        status = st.status(f"Investigating sensor {q.sensor} at {q.time:%d %b %Y, %H:%M} …", expanded=True)

        def listener(ev):
            events.append(ev)
            render_step(ev, status)

        inv.listener, inv.registry = listener, ExclusionRegistry()
        try:
            res = inv.investigate(ep, ctx, str(q.time), case=case_text)
        except (DailyLimitReached, LLMError) as e:
            status.update(label="Stopped", state="error", expanded=False)
            msg = ("The model's daily limit is used up. Add a new key to `.env` and ask again."
                   if isinstance(e, DailyLimitReached) else f"The model call failed: {e}")
            st.markdown(msg)
            st.session_state.chat.append({"role": "assistant", "text": msg})
            return
        finally:
            inv.listener = None
        n_tools = sum(e["type"] == "tool" for e in events)
        thought = f"Investigated for {time.time() - t0:.0f}s · {n_tools} tools · {res.n_llm_calls} model calls"
        status.update(label=thought, state="complete", expanded=False)
        item = {"role": "assistant", "result": res, "events": events, "t_alert": int(ep.t_alert),
                "flags_text": flags, "id": len(st.session_state.chat), "thought": thought,
                "answer": answer_html(q.sensor, f"{q.time.day} {q.time:%b %H:%M}", res, events),
                "truth": truth_for(log, q.sensor, t)}
        text, chips = item["answer"]
        st.markdown(text)
        st.markdown(chips, unsafe_allow_html=True)
        st.session_state.chat.append(item)
        st.rerun()
