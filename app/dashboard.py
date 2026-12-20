"""Local dashboard for the traffic-sensor forensics project.

Run:  streamlit run app/dashboard.py
Everything is read from local files; nothing is sent anywhere.

Pages
  Ask            - chat with the agent: "status of sensor 42 at 10 am on 5 June", every step shown live
  Runs overview  - scores of each agent run (coverage, accuracy, actions, cost)
  Case explorer  - one case: speed chart, the agent's steps, evidence, claims, decision, action
  Fake faults    - browse the injected faults of the benchmark
"""
import ast
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "app"))
from forensics import config as C  # noqa: E402
from forensics.agents import LABEL_TEXT, check_claims  # noqa: E402
from forensics.data import load_dataset  # noqa: E402
from forensics.recovery import ACCEPTABLE  # noqa: E402
from forensics.tools import CausalView, ToolContext, ToolRunner  # noqa: E402
from summarize_run import correct  # noqa: E402

st.set_page_config(page_title="Sensor Forensics", layout="wide")
SEED = 0
D = C.DATA_PROCESSED / f"seed{SEED}"
RUNS = C.OUTPUTS / "runs"
LABEL_NAMES = {**{k: f"{k} " + v.split(":")[0] for k, v in LABEL_TEXT.items()},
               "C6": "C6 I don't know", "NOFAULT": "no fault injected"}


@st.cache_resource
def load_all():
    ds = load_dataset()
    Xc = np.load(D / "corrupted.npy")
    log = pd.read_csv(D / "answer_log.csv")
    ep = pd.read_csv(D / "episodes.csv")
    with open(D / "reference.pkl", "rb") as f:
        ref = pickle.load(f)
    return ds, Xc, log, ep, ref


def load_run(path: Path) -> pd.DataFrame:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return pd.DataFrame(rows)


ds, Xc, log, EP, ref = load_all()
EPI = EP.set_index("episode_id")


def score(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["true"] = df.episode_id.map(EPI.label)
    df["correct"] = [correct(t, p) for t, p in zip(df.true, df.pred)]
    df["action_ok"] = [a in ACCEPTABLE.get(t, set()) for t, a in zip(df.true, df.action_final)]
    return df


def speed_chart(sensor: int, t_alert: int, t_decide: int, hours_before=6, hours_after=2, neighbours=()):
    a, b = max(t_decide - hours_before * 12, 0), min(t_decide + hours_after * 12, ds.T - 1)
    idx = np.arange(a, b + 1)
    ts = ds.timestamps[idx]
    exp, _ = ref.expected(ds.timestamps, idx, sensor)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts, y=exp, name="normal for this time", line=dict(color="#9aa5b1", dash="dot")))
    fig.add_trace(go.Scatter(x=ts, y=ds.X[idx, sensor], name="original (truth)",
                             line=dict(color="#2a9d8f", width=1.5, dash="dash")))
    y = Xc[idx, sensor].astype(float)
    y = np.where(y <= 0, np.nan, y)
    fig.add_trace(go.Scatter(x=ts, y=y, name="what the agent sees", line=dict(color="#1f3a5f", width=2.5)))
    for j in neighbours:
        yj = Xc[idx, j].astype(float)
        fig.add_trace(go.Scatter(x=ts, y=np.where(yj <= 0, np.nan, yj), name=f"neighbour {j}",
                                 line=dict(width=1), opacity=0.45))
    miss = ts[Xc[idx, sensor] <= 0]
    if len(miss):
        fig.add_trace(go.Scatter(x=miss, y=np.zeros(len(miss)) + 2, mode="markers", name="missing reading",
                                 marker=dict(color="#c0392b", symbol="x", size=7)))
    for r in log[(log.sensor == sensor) & (log.end >= a) & (log.start <= b)].itertuples():
        fig.add_vrect(x0=ds.timestamps[r.start], x1=ds.timestamps[min(r.end, ds.T - 1)],
                      fillcolor="#f4a261", opacity=0.18, line_width=0,
                      annotation_text=f"injected {r.kind}", annotation_position="top left")
    fig.add_vline(x=ds.timestamps[t_alert], line_color="#e76f51", line_dash="dot")
    fig.add_vline(x=ds.timestamps[t_decide], line_color="#264653")
    fig.add_vrect(x0=ds.timestamps[t_decide], x1=ts[-1], fillcolor="#bbbbbb", opacity=0.15, line_width=0,
                  annotation_text="future (hidden from agent)", annotation_position="top right")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="speed (mph)",
                      legend=dict(orientation="h", y=-0.2))
    return fig


page = st.sidebar.radio("Page", ["Ask", "Runs overview", "Case explorer", "Fake faults"])
run_files = sorted(RUNS.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)

# ------------------------------------------------------------------ chat
if page == "Ask":
    from ask_page import page as ask_page
    ask_page(ds, Xc, ref, log, EP, seed=SEED)

# ------------------------------------------------------------------ runs overview
elif page == "Runs overview":
    st.title("Agent runs")
    st.caption("C6 = 'I don't know' (not counted right or wrong). Where nothing was injected, "
               "C0 and C5 both count as correct.")
    if not run_files:
        st.info("No runs yet. Start one with scripts/run_agents.py.")
    rows = []
    for f in run_files:
        df = score(load_run(f))
        ans = df[df.pred != "C6"]
        rows.append({"run": f.stem, "cases": len(df),
                     "answered %": round(100 * len(ans) / len(df), 1) if len(df) else None,
                     "accuracy when answered %": round(100 * ans.correct.mean(), 1) if len(ans) else None,
                     "right action %": round(100 * df.action_ok.mean(), 1),
                     "false claims %": round(100 * df.n_claims_failed.sum() / max(df.n_claims.sum(), 1), 1),
                     "tools / case": round(df.n_tools.mean(), 2), "LLM calls / case": round(df.n_llm_calls.mean(), 2)})
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        pick = st.selectbox("Details for run", [f.stem for f in run_files])
        df = score(load_run(RUNS / f"{pick}.jsonl"))
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("True label vs. final answer")
            st.dataframe(pd.crosstab(df.true, df.pred), use_container_width=True)
        with c2:
            st.subheader("Which tools the agent used")
            st.bar_chart(pd.Series([t for ts in df.tools_used for t in ts]).value_counts())

# ------------------------------------------------------------------ case explorer
elif page == "Case explorer":
    st.title("Case explorer")
    if not run_files:
        st.info("No runs yet.")
        st.stop()
    run = st.sidebar.selectbox("Run", [f.stem for f in run_files])
    df = score(load_run(RUNS / f"{run}.jsonl"))
    df["title"] = [f"ep {e} | true {t} | answer {p} | {'✅' if c else ('🤷' if c is None else '❌')}"
                   for e, t, p, c in zip(df.episode_id, df.true, df.pred, df.correct)]
    only = st.sidebar.multiselect("Show only true label", sorted(df.true.unique()))
    view = df[df.true.isin(only)] if only else df
    choice = st.sidebar.radio("Case", view.title.tolist())
    r = view[view.title == choice].iloc[0]
    e = EPI.loc[r.episode_id]

    verdict = "✅ correct" if r.correct else ("🤷 said 'I don't know'" if r.correct is None else "❌ wrong")
    a, b, c, d = st.columns(4)
    a.metric("True answer", LABEL_NAMES.get(r.true, r.true))
    b.metric("Agent's answer", LABEL_NAMES.get(r.pred, r.pred), verdict, delta_color="off")
    c.metric("Action", f"{r.action_final}", "right action" if r.action_ok else "not the right action",
             delta_color="normal" if r.action_ok else "inverse")
    d.metric("Cost", f"{r.n_tools} tools", f"{r.n_llm_calls} LLM calls", delta_color="off")

    nb = ds.net.neighbours(int(r.sensor))
    show_nb = st.multiselect("Also plot neighbours", nb.tolist(), default=nb[:3].tolist())
    st.plotly_chart(speed_chart(int(r.sensor), int(e.t_alert), int(e.t_decide), neighbours=show_nb),
                    use_container_width=True)
    st.caption("Orange line = alert, dark line = decision time. Shaded orange = the fault we injected "
               "(hidden from the agent). Grey area on the right = future, never shown to the agent.")

    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("What the agent did, step by step")
        for k, step in enumerate(r.transcript, 1):
            rep = step["reply"]
            act = rep.get("action") or ("tool choice" if "tool" in rep or "tools" in rep else "?")
            with st.expander(f"Step {k}: {act}", expanded=(act == "decide")):
                st.json(rep)
        if r.notes:
            st.warning("\n".join(f"• {n}" for n in r.notes))
    with right:
        st.subheader("Evidence collected")
        # tools are deterministic, so the evidence is recomputed exactly as the agent saw it
        runner = ToolRunner(ToolContext(CausalView(Xc, ds.timestamps, int(r.t_decide)), ds.net, ref))
        for t in r.tools_used:
            ev = runner.call(t, int(r.sensor))
            with st.expander(f"{ev.eid} · {t}"):
                st.write(ev.summary)
                st.json(ev.values)
        st.subheader("Claims check")
        if r.claims:
            _, failed = check_claims(r.claims, runner.ledger)
            for cl in r.claims:
                bad = any(str(cl) in f for f in failed)
                st.write(("❌ " if bad else "✅ ") + f"{cl.get('evidence')}.{cl.get('field')} "
                         f"{cl.get('op')} {cl.get('value')}")
        else:
            st.write("No claims.")
        st.subheader("Evidence-based confidence")
        st.bar_chart(pd.Series(r.confidence))
        st.subheader("Recovery")
        st.write(f"Proposed **{r.action_proposed}** → final **{r.action_final}**")
        for chk in r.action_checks:
            st.write("• " + chk)

# ------------------------------------------------------------------ fake faults
else:
    st.title("Fake faults in the benchmark")
    st.caption("Injected into a copy of the data; the agents never see this list.")
    split = st.sidebar.selectbox("Split", ["test", "val", "train"])
    kind = st.sidebar.selectbox("Fault type", ["spike", "stuck", "drift", "dropout", "jam"])
    sub = log[(log.split == split) & (log.kind == kind)].reset_index(drop=True)
    st.write(f"{len(sub)} injected {kind} faults in {split}.")
    k = st.sidebar.number_input("Example #", 0, max(len(sub) - 1, 0), 0)
    r = sub.iloc[int(k)]
    nb = ds.net.neighbours(int(r.sensor))[:3].tolist()
    if kind == "jam":
        ev = log[(log.split == split) & (log.event_id == r.event_id) & (log.kind == "jam")]
        nb = [s for s in ev.sensor.tolist() if s != r.sensor][:4]
        st.write("Sensors in this jam (distance to the starting sensor, delay):")
        st.dataframe(pd.DataFrame([{"sensor": x.sensor, **ast.literal_eval(x.params)}
                                   for x in ev.itertuples()]), hide_index=True)
    st.plotly_chart(speed_chart(int(r.sensor), int(r.start), int(r.end), hours_before=4, hours_after=3,
                                neighbours=nb), use_container_width=True)
    st.json(r.to_dict())
