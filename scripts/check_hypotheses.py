"""PASS/FAIL table for the pre-registered tests in EVALUATION_TESTS.md (scoring only, no LLM calls).

Usage (final runs):
  python scripts/check_hypotheses.py --split test --per-class 10
Options:
  --ag adaptive_direct   which run file is "our agent" (AG)
  --budget 4             budget of the agent runs
  --tag p4               tag used in the run file names (if any)
  --seeds 0 1 2          seeds for the non-LLM tests (H1); the LLM runs use --seed (default 0)

Reads   outputs/runs/<split>_<variant>_b<budget>_s<seed>_n<per-class>[_<tag>].jsonl  (agent runs)
        data/processed/seed*/features.csv.gz, episodes.csv, answer_log.csv           (scoring only)
Writes  outputs/hypotheses/<split>_s<seed>_n<per-class>/results.csv, results.md, ablation_replay.csv,
        per_case.csv;  a test whose inputs are missing is reported as NOT RUN, never skipped silently.

Statistics (fixed in EVALUATION_TESTS.md section 0): paired bootstrap over cases (2,000 resamples,
95% CI of the difference) and, for paired right/wrong outcomes, exact McNemar. For H1 the seeds are
pooled with a bootstrap stratified by seed; per-seed results are printed as well.

Ablations by replay (no Groq calls): the variants "no claim check" and "no confidence gate" are
re-scored from the saved AG transcripts:
  * no claim check: the decision the claim checker saw first (before any "claims not supported"
    feedback) is accepted without checking; the confidence gate is still applied, with the evidence
    available at that moment.
  * no confidence gate: the adjudicator's first decision (before any gate push) is used; the claim
    check is still applied (if it fails and the agent revised, the revised decision is used).
  * neither: the first decision, accepted as it is.
This is an approximation of separate runs (a real run without the checks could have taken a
different path afterwards); see EVALUATION_TESTS.md section 7.
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics import config as C  # noqa: E402
from forensics import baselines as B  # noqa: E402
from forensics.agents import FIXED_ORDER, check_claims  # noqa: E402
from forensics.confidence import CLASSES  # noqa: E402
from forensics.data import load_dataset  # noqa: E402
from forensics.evaluate import score_recovery, oracle_recovery  # noqa: E402
from forensics.recovery import ACCEPTABLE  # noqa: E402
from forensics.tools import CausalView, ToolContext, ToolRunner  # noqa: E402

N_BOOT = 2000
NOT_RUN, PASS, FAIL, INFO = "NOT RUN", "PASS", "FAIL", "REPORT"
DETECTOR_TOOL = {1: "deviation", 2: "missing", 4: "flatline"}


# =============================================================================== helpers
def ok_vec(labels, pred):
    """Right/wrong per case; C6 (abstain) counts as not right."""
    pred = np.asarray(pred, dtype=object)
    return np.array([p != "C6" for p in pred]) & B.is_correct(labels, pred)


_CODE = {c: i for i, c in enumerate(CLASSES)}


def _codes(x):
    return np.array([_CODE.get(v, -1) for v in x], dtype=np.int64)


def f1_from_codes(t, p):
    """Macro-F1 over C0-C5 from integer codes (-1 = not a class, e.g. C6). Same as sklearn's
    precision_recall_fscore_support(average='macro', labels=CLASSES, zero_division=0)."""
    k = len(CLASSES)
    tp = np.bincount(t[(t == p) & (t >= 0)], minlength=k)[:k].astype(float)
    n_true = np.bincount(t[t >= 0], minlength=k)[:k].astype(float)
    n_pred = np.bincount(p[p >= 0], minlength=k)[:k].astype(float)
    prec = np.divide(tp, n_pred, out=np.zeros(k), where=n_pred > 0)
    rec = np.divide(tp, n_true, out=np.zeros(k), where=n_true > 0)
    f = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    return float(f.mean())


def macro_f1(labels, pred):
    """Macro-F1 over C0-C5 (NOFAULT credited as C0/C5, D13). C6 counts as a miss for recall."""
    labels, pred = np.asarray(labels), np.asarray(pred, dtype=object)
    tr = B.credited_truth(labels, pred)
    return f1_from_codes(_codes(tr), _codes(pred))


def boot_idx(n, seed=0, strata=None):
    rng = np.random.default_rng(seed)
    if strata is None:
        for _ in range(N_BOOT):
            yield rng.integers(0, n, n)
    else:
        groups = [np.flatnonzero(strata == g) for g in np.unique(strata)]
        for _ in range(N_BOOT):
            yield np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])


def paired_diff(stat, n, seed=0, strata=None):
    """stat(idx) -> difference A - B on resampled cases. Returns (point, lo, hi)."""
    point = stat(np.arange(n))
    vals = np.array([stat(b) for b in boot_idx(n, seed, strata)], float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return point, np.nan, np.nan
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, lo, hi


def mcnemar(a_ok, b_ok):
    """Exact McNemar p-value for paired right/wrong outcomes."""
    a_ok, b_ok = np.asarray(a_ok, bool), np.asarray(b_ok, bool)
    n01, n10 = int((~a_ok & b_ok).sum()), int((a_ok & ~b_ok).sum())
    if n01 + n10 == 0:
        return 1.0, n10, n01
    return float(stats.binomtest(n10, n01 + n10, 0.5).pvalue), n10, n01


def ci_excludes_zero(lo, hi, direction):
    """direction +1: CI entirely above 0; -1: entirely below 0."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return False
    return lo > 0 if direction > 0 else hi < 0


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return f"{x:.{nd}f}" if isinstance(x, (float, np.floating)) else str(x)


def fmt_ci(p, lo, hi, nd=3):
    return f"{fmt(p, nd)} [{fmt(lo, nd)}, {fmt(hi, nd)}]"


class Results:
    def __init__(self):
        self.rows = []

    def add(self, tid, name, status, value="", criterion="", n="", note=""):
        self.rows.append({"id": tid, "test": name, "status": status, "value": value,
                          "criterion": criterion, "n": n, "note": note})

    def df(self):
        return pd.DataFrame(self.rows)


# =============================================================================== loading
def run_path(split, variant, budget, seed, per_class, tag):
    t = f"_{tag}" if tag else ""
    return C.OUTPUTS / "runs" / f"{split}_{variant}_b{budget}_s{seed}_n{per_class}{t}.jsonl"


def load_run(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return pd.DataFrame(rows) if rows else None


class Ctx:
    """Data needed to rebuild evidence ledgers (tools are deterministic and causal)."""

    def __init__(self, seed):
        d = C.DATA_PROCESSED / f"seed{seed}"
        self.ds = load_dataset()
        self.Xc = np.load(d / "corrupted.npy")
        with open(d / "reference.pkl", "rb") as f:
            self.ref = pickle.load(f)
        with open(d / "confidence.pkl", "rb") as f:
            self.conf = pickle.load(f)
        self.ep = pd.read_csv(d / "episodes.csv").set_index("episode_id")
        self.log = pd.read_csv(d / "answer_log.csv").set_index("inj_id")
        self.feats = pd.read_csv(d / "features.csv.gz")
        self._ledgers = {}

    def ledger(self, episode_id, sensor, t_decide, tools):
        key = (episode_id, tuple(tools))
        if key not in self._ledgers:
            ctx = ToolContext(CausalView(self.Xc, self.ds.timestamps, int(t_decide)), self.ds.net, self.ref)
            r = ToolRunner(ctx)
            for t in tools:
                r.call(t, int(sensor))
            self._ledgers[key] = r.ledger
        return self._ledgers[key]

    def probs(self, ledger):
        return self.conf.from_ledger({e.tool: e.values for e in ledger})

    def raw_probs(self, ledger):
        row = {c: np.nan for c in self.conf.columns}
        for e in ledger:
            for k, v in e.values.items():
                c = f"{e.tool}.{k}"
                if c in row and v is not None and not isinstance(v, (list, dict)):
                    row[c] = float(v)
        return dict(zip(CLASSES, self.conf.model.predict_proba(pd.DataFrame([row])[self.conf.columns])[0]))


# =============================================================================== replay of ablations
_EID = re.compile(r"^\[E(\d+)\]", re.M)


def _decides(transcript):
    """Adjudicator decide replies in order: (index, reply, n_evidence_seen)."""
    out = []
    for i, t in enumerate(transcript or []):
        rep = t.get("reply") or {}
        req = t.get("request_last") or ""
        if isinstance(rep, dict) and rep.get("action") == "decide" and "label" in rep:
            ev = _EID.findall(req.split("Evidence so far:", 1)[-1]) if "Evidence so far:" in req else []
            out.append((i, rep, len(ev)))
    return out


def _gate_ok(probs, label, thr):
    top = max(probs, key=probs.get)
    return top == label and probs.get(label, 0) >= thr


def replay(rec, cx: Ctx, thr) -> dict:
    """Decisions of AG without claim check / without gate / without both, from one AG record."""
    tools = rec["tools_used"]
    led_full = cx.ledger(rec["episode_id"], rec["sensor"], rec["t_decide"], tools)
    tr = rec.get("transcript") or []
    dec = _decides(tr)
    out = {"episode_id": rec["episode_id"]}
    if not dec:                           # no decision at all (call cap etc.)
        for k in ("noverify", "nogate", "neither"):
            out[f"pred_{k}"], out[f"unsupported_{k}"] = "C6", False
        return out

    def checked(rep, n_ev):
        led = led_full[:n_ev] if n_ev else led_full
        n, failed = check_claims(rep.get("claims", []), led)
        lab = rep.get("label")
        return lab if lab in CLASSES else "C6", (bool(failed) or n == 0), led

    # index of the decide reply that received "claims not supported" feedback (verifier fired)
    revised_at = None
    for i, t in enumerate(tr):
        if "Some claims are not supported by the evidence" in (t.get("request_last") or ""):
            prev = [d for d in dec if d[0] < i]
            if prev:
                revised_at = prev[-1]
            break

    # -- no claim check: the decision the verifier judged first; if it never fired, the final decision
    rep, n_ev = (revised_at[1], revised_at[2]) if revised_at else (dec[-1][1], dec[-1][2])
    lab, unsup, led = checked(rep, n_ev)
    pred = lab if (lab != "C6" and _gate_ok(cx.probs(led), lab, thr)) else "C6"
    out["pred_noverify"], out["unsupported_noverify"] = pred, unsup and pred != "C6"

    # -- no gate: first decision; claim check kept (one revision allowed, as in the real agent)
    first = dec[0]
    lab, unsup, _ = checked(first[1], first[2])
    if unsup and len(dec) > 1:
        lab, unsup, _ = checked(dec[1][1], dec[1][2])
    out["pred_nogate"] = "C6" if (unsup or lab == "C6") else lab
    out["unsupported_nogate"] = False

    # -- neither: first decision as it is
    lab, unsup, _ = checked(first[1], first[2])
    out["pred_neither"], out["unsupported_neither"] = lab, unsup and lab != "C6"
    return out


# =============================================================================== main
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows console
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0, help="seed of the LLM runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds for H1 (no LLM)")
    ap.add_argument("--budget", type=int, default=4)
    ap.add_argument("--ag", default="adaptive_direct")
    ap.add_argument("--tag", default="")
    ap.add_argument("--skip-h1", action="store_true", help="skip the H1 classifiers (a few minutes of CPU)")
    args = ap.parse_args()

    R = Results()
    out_dir = C.OUTPUTS / "hypotheses" / f"{args.split}_s{args.seed}_n{args.per_class}{'_' + args.tag if args.tag else ''}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ H1 (no LLM, full split)
    if args.skip_h1:
        for t in ("H1-1", "H1-2", "H1-3"):
            R.add(t, "H1", NOT_RUN, note="--skip-h1")
    else:
        h1(R, args.seeds, args.split)

    # ------------------------------------------------------------------ agent runs
    cx = Ctx(args.seed)
    thr = 0.75   # VariantConfig.agree_threshold (D14)
    names = {"AG": args.ag, "FX": "fixed", "SA": "single", "SA+": "single_gated"}
    runs = {}
    for k, v in names.items():
        df = load_run(run_path(args.split, v, args.budget, args.seed, args.per_class, args.tag))
        if df is not None:
            runs[k] = df
    other_budgets = {}
    for b in (2, 3, 4):
        for k in ("AG", "FX"):
            df = load_run(run_path(args.split, names[k], b, args.seed, args.per_class, args.tag))
            if df is not None:
                other_budgets[(k, b)] = df
    print("agent runs found:", {k: len(v) for k, v in runs.items()},
          "| budgets:", sorted({b for _, b in other_budgets}))

    if "AG" not in runs:
        R.add("ALL", "agent tests", NOT_RUN, note=f"no AG run file {run_path(args.split, args.ag, args.budget, args.seed, args.per_class, args.tag).name}")
        finish(R, out_dir)
        return

    # common case set
    ids = set(runs["AG"].episode_id)
    validity(R, runs, other_budgets, args.budget)
    for k in list(runs):
        runs[k] = runs[k].drop_duplicates("episode_id").set_index("episode_id")
    common = sorted(set.intersection(*[set(v.index) for v in runs.values()]))
    labels = cx.ep.loc[common, "label"].to_numpy()
    P = {k: v.loc[common, "pred"].to_numpy(dtype=object) for k, v in runs.items()}

    # evidence-based confidence per case, for AURC (method's label, evidence probability of it)
    def conf_score(df):
        sc, lab = [], []
        for eid in common:
            r = df.loc[eid]
            l = r["pred"] if r["pred"] != "C6" else (r.get("llm_label") if r.get("llm_label") in CLASSES else None)
            pr = r["confidence"] or {}
            if l is None:
                l = max(pr, key=pr.get) if pr else "C0"
            sc.append(pr.get(l, 0.0) + (1.0 if r["pred"] != "C6" else 0.0))   # answered cases rank first
            lab.append(l)
        return np.array(sc), np.array(lab, dtype=object)

    # replay ablations
    rep = pd.DataFrame([replay(runs["AG"].loc[e].to_dict() | {"episode_id": e}, cx, thr) for e in common]).set_index("episode_id")
    rep.to_csv(out_dir / "ablation_replay.csv")
    for k in ("noverify", "nogate", "neither"):
        P[f"AG-{k}"] = rep.loc[common, f"pred_{k}"].to_numpy(dtype=object)

    # baselines on the same cases
    feats = cx.feats
    tr, va = B.split(feats, "train"), B.split(feats, "val")
    cases = feats.set_index("episode_id").loc[common].reset_index()
    rules = B.tune_rules(tr)
    for k in range(1, len(FIXED_ORDER) + 1):
        P[f"FX-{k}"] = B.rule_cascade(B.mask_to_tools(cases, FIXED_ORDER[:k]), rules)
    xgb = B.fit_classifier("xgboost", tr, B.feature_cols(feats), seed=args.seed)
    rf = B.fit_classifier("random_forest", tr, B.feature_cols(feats), seed=args.seed)
    Pxgb, Prf = xgb(cases), rf(cases)
    P["XGB"], P["RF"] = B.proba_to_pred(Pxgb), B.proba_to_pred(Prf)
    xthr = B.choose_threshold(va.label, xgb(va))
    P["XGB-gated"] = np.where(Pxgb.max(1) >= xthr, P["XGB"], "C6")

    n = len(common)
    h2(R, runs, P, labels, common, n, conf_score, other_budgets, cx, args)
    h3(R, runs, P, labels, common, rep, cx, n)
    scenarios(R, P, labels, common, cx, cases)
    recovery(R, runs, common, args)
    cost(R, runs)

    per_case = pd.DataFrame({"episode_id": common, "true": labels, **{k: v for k, v in P.items()}})
    per_case.to_csv(out_dir / "per_case.csv", index=False)
    summary_table(P, labels, runs, out_dir)
    finish(R, out_dir)


# =============================================================================== test groups
def validity(R, runs, other_budgets, budget):
    sets = {k: set(v.episode_id) for k, v in runs.items()}
    same = len({frozenset(s) for s in sets.values()}) == 1
    R.add("V5", "same cases for every method", PASS if same else FAIL,
          value=", ".join(f"{k}:{len(s)}" for k, s in sets.items()), criterion="identical episode_id sets",
          note="" if same else "scored on the intersection")
    dup = {k: int(v.episode_id.duplicated().sum()) for k, v in runs.items()}
    if any(dup.values()):
        R.add("V5b", "no duplicated episodes", FAIL, value=str(dup))
    over = {}
    for k, v in list(runs.items()) + [(f"{k}@b{b}", v) for (k, b), v in other_budgets.items()]:
        b = int(v.budget.iloc[0]) if "budget" in v else budget
        over[k] = int((v.n_tools > b).sum())
    R.add("V6", "budget respected", PASS if not any(over.values()) else FAIL,
          value=str(over), criterion="0 cases over budget")
    commits = {k: (set(v.git_commit.dropna()) if "git_commit" in v else set()) for k, v in runs.items()}
    dirty = {k: bool(v.git_dirty.fillna(True).any()) if "git_dirty" in v else None for k, v in runs.items()}
    allc = set().union(*commits.values())
    if not allc:
        R.add("V8", "frozen version recorded", FAIL, value="no git_commit in run files",
              criterion="one commit hash, clean tree", note="runs made before the runner recorded it")
    else:
        okv = len(allc) == 1 and not any(v for v in dirty.values() if v is not None) and all(commits.values())
        R.add("V8", "frozen version recorded", PASS if okv else FAIL,
              value=f"commits {sorted(c[:8] for c in allc)}; dirty {dirty}", criterion="one commit hash, clean tree")
    for t, name in (("V1", "no future data"), ("V3", "faults only where logged"), ("V4", "claim checker works")):
        R.add(t, name, INFO, note="pytest tests/ (run separately)")
    R.add("V2", "no answer log / clean data in methods", INFO, note="code review")
    R.add("V7", "test split untouched during tuning", INFO, note="git history; dev runs only on val")


def h1(R, seeds, split):
    res = {}
    for s in seeds:
        f = C.DATA_PROCESSED / f"seed{s}" / "features.csv.gz"
        if not f.exists():
            continue
        feats = pd.read_csv(f)
        tr, te = B.split(feats, "train"), B.split(feats, split)
        for kind in ("random_forest", "xgboost"):
            for g, tools in B.TOOL_GROUPS.items():
                fit = B.fit_classifier(kind, tr, B.feature_cols(feats, tools), seed=s)
                res[(s, kind, g)] = B.proba_to_pred(fit(te))
        res[(s, "labels")] = te.label.to_numpy()
        print(f"H1: seed {s} done", flush=True)
    seeds = sorted({k[0] for k in res})
    if not seeds:
        for t in ("H1-1", "H1-2", "H1-3"):
            R.add(t, "H1", NOT_RUN, note="no features")
        return
    labels = np.concatenate([res[(s, "labels")] for s in seeds])
    strata = np.concatenate([np.full(len(res[(s, "labels")]), s) for s in seeds])

    def pooled(kind, g):
        return np.concatenate([res[(s, kind, g)] for s in seeds])

    def per_seed_f1(kind, g):
        return [round(macro_f1(res[(s, "labels")], res[(s, kind, g)]), 3) for s in seeds]

    for tid, other in (("H1-1", "temporal"), ("H1-2", "spatial")):
        passes, vals = [], []
        for kind in ("random_forest", "xgboost"):
            a, b = pooled(kind, "combined"), pooled(kind, other)
            ta, pa = _codes(B.credited_truth(labels, a)), _codes(a)
            tb, pb = _codes(B.credited_truth(labels, b)), _codes(b)

            def st(i, ta=ta, pa=pa, tb=tb, pb=pb):
                return f1_from_codes(ta[i], pa[i]) - f1_from_codes(tb[i], pb[i])
            p, lo, hi = paired_diff(st, len(labels), strata=strata)
            passes.append(ci_excludes_zero(lo, hi, +1))
            vals.append(f"{'RF' if kind == 'random_forest' else 'XGB'} ΔF1 {fmt_ci(p, lo, hi)} "
                        f"(per seed comb {per_seed_f1(kind, 'combined')} vs {per_seed_f1(kind, other)})")
        R.add(tid, f"combined vs {other}-only (macro-F1)", PASS if all(passes) else FAIL, value="; ".join(vals),
              criterion="ΔF1 > 0, CI excludes 0, RF and XGB", n=len(labels), note=f"seeds {seeds}, pooled")
    # H1-3: F1 of C5 on {C5, C1, C3}
    m = np.isin(labels, ["C5", "C1", "C3"])
    vals, passes = [], []
    for kind in ("random_forest", "xgboost"):
        a, b = pooled(kind, "combined")[m], pooled(kind, "temporal")[m]
        lab = labels[m]

        def f5(l, p):
            return f1_score(l == "C5", p == "C5", zero_division=0)

        def st(i, a=a, b=b, lab=lab):
            return f5(lab[i], a[i]) - f5(lab[i], b[i])
        p, lo, hi = paired_diff(st, m.sum(), strata=strata[m])
        passes.append(ci_excludes_zero(lo, hi, +1))
        vals.append(f"{'RF' if kind == 'random_forest' else 'XGB'} ΔF1(C5) {fmt_ci(p, lo, hi)}")
    R.add("H1-3", "jam vs fault: F1 of C5, combined vs temporal", PASS if all(passes) else FAIL,
          value="; ".join(vals), criterion="combined > temporal-only (CI excludes 0)", n=int(m.sum()))


def aurc(score, label_ok):
    """Area under the risk-coverage curve (lower is better). Cases sorted by confidence."""
    o = np.argsort(-np.asarray(score), kind="stable")
    ok = np.asarray(label_ok, float)[o]
    risk = 1 - np.cumsum(ok) / np.arange(1, len(ok) + 1)
    return float(risk.mean())


def h2(R, runs, P, labels, common, n, conf_score, other_budgets, cx, args):
    # H2-1: AG vs FX, AURC at budgets 2/3/4
    if "FX" in runs:
        wins, vals = 0, []
        budgets = sorted({b for (k, b) in other_budgets if k == "AG"} & {b for (k, b) in other_budgets if k == "FX"})
        for b in budgets:
            ag = other_budgets[("AG", b)].drop_duplicates("episode_id").set_index("episode_id")
            fx = other_budgets[("FX", b)].drop_duplicates("episode_id").set_index("episode_id")
            cc = sorted(set(ag.index) & set(fx.index))
            lab = cx.ep.loc[cc, "label"].to_numpy()

            def sc(df):
                s, l = [], []
                for e in cc:
                    r = df.loc[e]
                    pr = r["confidence"] or {}
                    lb = r["pred"] if r["pred"] != "C6" else (r["llm_label"] if r["llm_label"] in CLASSES else max(pr, key=pr.get))
                    s.append(pr.get(lb, 0) + (r["pred"] != "C6"))
                    l.append(lb)
                return np.array(s), np.array(l, dtype=object)
            sa, la = sc(ag)
            sf, lf = sc(fx)
            oa, of = B.is_correct(lab, la), B.is_correct(lab, lf)

            def st(i):
                return aurc(sa[i], oa[i]) - aurc(sf[i], of[i])
            p, lo, hi = paired_diff(st, len(cc))
            w = ci_excludes_zero(lo, hi, -1)
            wins += w
            vals.append(f"b{b}: ΔAURC {fmt_ci(p, lo, hi)}")
        status = NOT_RUN if not budgets else (PASS if wins >= 2 else FAIL)
        R.add("H2-1", "AG vs FX at equal budget (AURC)", status, value="; ".join(vals),
              criterion="AG lower AURC at ≥2 of 3 budgets, CI excludes 0",
              note=f"budgets run: {budgets}" + ("" if len(budgets) >= 2 else "; needs ≥2 budgets to pass"))
        # matched-coverage selective accuracy at the main budget (reported)
        sa, la = conf_score(runs["AG"])
        sf, lf = conf_score(runs["FX"])
        cov = float((P["AG"] != "C6").mean())
        k = max(1, int(round(cov * n)))
        acc_ag = B.is_correct(labels, la)[np.argsort(-sa, kind="stable")[:k]].mean()
        acc_fx = B.is_correct(labels, lf)[np.argsort(-sf, kind="stable")[:k]].mean()
        R.add("H2-1b", f"selective accuracy at AG's coverage ({cov:.2f}), b{args.budget}", INFO,
              value=f"AG {acc_ag:.3f} vs FX {acc_fx:.3f}", n=n)
    else:
        R.add("H2-1", "AG vs FX at equal budget (AURC)", NOT_RUN, note="no FX run")

    # H2-2: AG vs FX-k rule pipeline
    f_ag = macro_f1(labels, P["AG"])
    f_fx7 = macro_f1(labels, P[f"FX-{len(FIXED_ORDER)}"])
    tools_ag = runs["AG"].loc[common].n_tools.mean()
    curve = ", ".join(f"k{k}:{macro_f1(labels, P[f'FX-{k}']):.3f}" for k in range(1, len(FIXED_ORDER) + 1))
    R.add("H2-2", "AG vs fixed rule pipeline FX-k", PASS if (f_ag >= f_fx7 - 0.02 and tools_ag < 7) else FAIL,
          value=f"AG macro-F1 {f_ag:.3f} with {tools_ag:.2f} tools; FX-7 {f_fx7:.3f}; curve {curve}",
          criterion="AG ≥ FX-7 − 0.02 with < 7 mean tools", n=n, note="C6 counts as a miss in AG's F1")

    # H2-3: AG vs SA
    if "SA" in runs:
        def f_ans(lab, pred):
            m = pred != "C6"
            return macro_f1(lab[m], pred[m]) if m.any() else np.nan

        def st(i):
            return f_ans(labels[i], P["AG"][i]) - f_ans(labels[i], P["SA"][i])
        p, lo, hi = paired_diff(st, n)
        u_ag = unsupported_first(runs["AG"], common, cx)
        u_sa = unsupported_first(runs["SA"], common, cx)
        better_f1 = ci_excludes_zero(lo, hi, +1)
        worse_f1 = ci_excludes_zero(lo, hi, -1)
        # unsupported-claim rate: paired bootstrap of the difference in rates
        p2, lo2, hi2 = paired_diff(lambda i: u_ag[i].mean() - u_sa[i].mean(), n)
        better_u = ci_excludes_zero(lo2, hi2, -1)
        worse_u = ci_excludes_zero(lo2, hi2, +1)
        okk = (better_f1 and not worse_u) or (better_u and not worse_f1)
        R.add("H2-3", "AG vs single agent", PASS if okk else FAIL,
              value=f"ΔF1(answered) {fmt_ci(p, lo, hi)}; unsupported-claim rate before verification "
                    f"AG {u_ag.mean():.3f} vs SA {u_sa.mean():.3f}, Δ {fmt_ci(p2, lo2, hi2)}",
              criterion="AG better on one, not significantly worse on the other", n=n)
    else:
        R.add("H2-3", "AG vs single agent", NOT_RUN, note="no SA run (option A)")

    if "SA+" in runs:
        sa, la = conf_score(runs["AG"])
        sb, lb = conf_score(runs["SA+"])
        oa, ob = B.is_correct(labels, la), B.is_correct(labels, lb)
        p, lo, hi = paired_diff(lambda i: aurc(sa[i], oa[i]) - aurc(sb[i], ob[i]), n)
        R.add("H2-4", "AG vs SA+ (AURC)", PASS if ci_excludes_zero(lo, hi, -1) else FAIL,
              value=f"ΔAURC {fmt_ci(p, lo, hi)}", criterion="AG lower, CI excludes 0", n=n)
    else:
        R.add("H2-4", "AG vs SA+ (AURC)", NOT_RUN, note="single_gated not in the reduced plan")

    # H2-5: efficiency, tools per confident decision
    if "FX" in runs:
        ta = runs["AG"].loc[common].n_tools.to_numpy(float)
        tf = runs["FX"].loc[common].n_tools.to_numpy(float)
        aa, af = P["AG"] != "C6", P["FX"] != "C6"

        def st(i):
            a, f = aa[i], af[i]
            return (ta[i][a].mean() if a.any() else np.nan) - (tf[i][f].mean() if f.any() else np.nan)
        p, lo, hi = paired_diff(st, n)
        R.add("H2-5", "efficiency: tools per confident decision", PASS if ci_excludes_zero(lo, hi, -1) else FAIL,
              value=f"AG {ta[aa].mean():.2f} vs FX {tf[af].mean():.2f}; Δ {fmt_ci(p, lo, hi)}; "
                    f"coverage AG {aa.mean():.2f}, FX {af.mean():.2f}",
              criterion="AG fewer, CI excludes 0", n=n)
    else:
        R.add("H2-5", "efficiency", NOT_RUN, note="no FX run")

    # H2-6: first tool matches the detector that fired
    ag = runs["AG"].loc[common]
    hits = []
    for e, r in ag.iterrows():
        det = int(cx.ep.loc[e, "detectors"])
        want = {t for bit, t in DETECTOR_TOOL.items() if det & bit}
        if r.tools_used and want:
            hits.append(r.tools_used[0] in want)
    rate = float(np.mean(hits)) if hits else np.nan
    R.add("H2-6", "first tool matches the detector", PASS if rate >= 0.8 else FAIL, value=f"{rate:.3f}",
          criterion="≥ 0.80", n=len(hits))


def unsupported_first(df, common, cx):
    """Per case: did the FIRST decision (before any verification feedback) contain an unsupported claim?"""
    out = []
    for e in common:
        r = df.loc[e]
        dec = _decides(r.get("transcript"))
        if dec:
            _, rep, n_ev = dec[0]
            led = cx.ledger(e, r["sensor"], r["t_decide"], r["tools_used"])
            n, failed = check_claims(rep.get("claims", []), led[:n_ev] if n_ev else led)
            out.append(bool(failed) or n == 0)
        else:
            # single agent: the final decision is the only one; its claims vs the full ledger
            led = cx.ledger(e, r["sensor"], r["t_decide"], r["tools_used"])
            if r.get("llm_label") in CLASSES:
                n, failed = check_claims(r.get("claims") or [], led)
                out.append(bool(failed) or n == 0)
            else:
                out.append(False)
    return np.array(out, bool)


def h3(R, runs, P, labels, common, rep, cx, n):
    ag = runs["AG"].loc[common]
    # H3-1 verifier removes unsupported claims
    unsup_ag = []
    for e, r in ag.iterrows():
        if r["pred"] != "C6":
            led = cx.ledger(e, r["sensor"], r["t_decide"], r["tools_used"])
            k, failed = check_claims(r["claims"], led)
            unsup_ag.append(bool(failed) or k == 0)
    ua = float(np.mean(unsup_ag)) if unsup_ag else 0.0
    acc_nv = P["AG-noverify"] != "C6"
    un = rep.loc[common, "unsupported_noverify"].to_numpy(bool)
    unv = float(un[acc_nv].mean()) if acc_nv.any() else np.nan
    R.add("H3-1", "verifier removes unsupported claims", PASS if (ua == 0 and unv > 0) else FAIL,
          value=f"AG {ua:.3f} of {len(unsup_ag)} accepted; no-verifier (replay) {fmt(unv)} of {int(acc_nv.sum())}",
          criterion="AG = 0 and no-verifier > 0", n=n, note="no-verifier by replay")

    # H3-2 abstention lowers error
    ans_a, ans_b = P["AG"] != "C6", P["AG-nogate"] != "C6"

    def err(lab, pred):
        m = pred != "C6"
        return 1 - B.is_correct(lab[m], pred[m]).mean() if m.any() else np.nan
    p, lo, hi = paired_diff(lambda i: err(labels[i], P["AG"][i]) - err(labels[i], P["AG-nogate"][i]), n)
    cov = ans_a.mean()
    R.add("H3-2", "abstention (gate) lowers error on answered cases",
          PASS if (ci_excludes_zero(lo, hi, -1) and cov >= 0.6) else FAIL,
          value=f"error AG {err(labels, P['AG']):.3f} (coverage {cov:.2f}) vs no-gate {err(labels, P['AG-nogate']):.3f} "
                f"(coverage {ans_b.mean():.2f}); Δ {fmt_ci(p, lo, hi)}",
          criterion="AG lower, CI excludes 0, coverage ≥ 0.60", n=n, note="no-gate by replay")

    # H3-3 abstention targeted at hard subsets (S1 jam start, S5 isolated sensor)
    hard = hard_mask(cx, common)
    ab = P["AG"] == "C6"
    rh = ab[hard].mean() if hard.any() else np.nan
    re_ = ab[~hard].mean() if (~hard).any() else np.nan
    okk = hard.any() and np.isfinite(re_) and (rh >= 2 * re_ if re_ > 0 else rh > 0)
    R.add("H3-3", "abstention targeted (hard vs easy)", PASS if okk else FAIL,
          value=f"abstain hard {fmt(rh)} (n={int(hard.sum())}) vs easy {fmt(re_)} (n={int((~hard).sum())})",
          criterion="hard ≥ 2× easy", n=n, note="hard = S1 ∪ S5; small n" if hard.sum() < 10 else "")

    # H3-4 calibration of the final evidence confidence
    Pm = np.array([[ag.loc[e, "confidence"].get(c, 0) for c in CLASSES] for e in common], float)
    raw = np.array([[cx.raw_probs(cx.ledger(e, ag.loc[e, "sensor"], ag.loc[e, "t_decide"],
                                            ag.loc[e, "tools_used"])).get(c, 0) for c in CLASSES] for e in common])
    e_cal, b_cal, b_raw = B.ece(labels, Pm), B.brier(labels, Pm), B.brier(labels, raw)
    R.add("H3-4", "confidence calibrated", PASS if (e_cal <= 0.05 and b_cal <= b_raw) else FAIL,
          value=f"ECE {e_cal:.3f}; Brier {b_cal:.3f} vs uncalibrated {b_raw:.3f}",
          criterion="ECE ≤ 0.05 and Brier ≤ uncalibrated", n=n, note="ECE on few cases is noisy")
    R.add("H3-5", "explanations sound (human check)", NOT_RUN, note="needs a person; 50 blind reports")


def _jam_seed(cx, e):
    row = cx.ep.loc[e]
    if row.label != "C5" or row.inj_id < 0:
        return None
    try:
        params = eval(cx.log.loc[int(row.inj_id), "params"], {"__builtins__": {}})   # stored as a dict literal
        return int(params.get("seed")) == int(row.sensor)
    except Exception:
        return None


def hard_mask(cx, common):
    return np.array([(_jam_seed(cx, e) is True) or int(cx.ep.loc[e, "sensor"]) == 26 for e in common])


def scenarios(R, P, labels, common, cx, cases):
    ep = cx.ep.loc[common]
    hour = pd.to_datetime([str(cx.ds.timestamps[int(t)]) for t in ep.t_decide]).hour.to_numpy()
    comps = ["AG", "FX", "XGB"]
    comps = [c for c in comps if c in P]

    def rate(mask, fn):
        return {c: (float(fn(P[c][mask], labels[mask]).mean()) if mask.any() else np.nan) for c in comps}

    def show(d):
        return ", ".join(f"{k} {fmt(v)}" for k, v in d.items())

    def lower_than_all(d, others):
        return all(np.isfinite(d["AG"]) and np.isfinite(d[o]) and d["AG"] < d[o] for o in others if o in d)

    others = [c for c in ("FX", "XGB") if c in P]
    jam_seed = np.array([_jam_seed(cx, e) for e in common], dtype=object)
    s1 = jam_seed == True  # noqa: E712
    d = rate(s1, lambda p, l: np.isin(p, ["C1", "C2", "C3", "C4"]))
    R.add("S1", "jam start: false-fault rate", (PASS if lower_than_all(d, others) else FAIL) if s1.any() else NOT_RUN,
          value=show(d), criterion="AG lower than XGB and FX", n=int(s1.sum()))
    s2 = jam_seed == False  # noqa: E712
    d = rate(s2, lambda p, l: p == "C5")
    R.add("S2", "jam spreading: C5 recall", (PASS if d["AG"] >= d.get("XGB", 0) - 0.02 else FAIL) if s2.any() else NOT_RUN,
          value=show(d), criterion="AG ≥ XGB − 0.02", n=int(s2.sum()))
    s3 = (labels == "NOFAULT") & (hour < 5)
    d = rate(s3, lambda p, l: p == "C2")
    R.add("S3", "night free flow: false C2 rate", (PASS if d["AG"] <= d.get("XGB", 1) else FAIL) if s3.any() else NOT_RUN,
          value=show(d), criterion="AG ≤ XGB", n=int(s3.sum()))
    over = np.array([(cx.ep.loc[e, "label"] == "C4" and int(cx.log.loc[int(cx.ep.loc[e, "inj_id"]), "end"])
                      <= int(cx.ep.loc[e, "t_decide"])) for e in common])
    d = rate(over, lambda p, l: p == "C4")
    R.add("S4", "dropout already over: C4 recall", (PASS if d["AG"] >= 0.8 else FAIL) if over.any() else NOT_RUN,
          value=show(d), criterion="AG ≥ 0.80", n=int(over.sum()))
    iso = ep.sensor.to_numpy() == 26
    if iso.any():
        ag_iso = [r for e, r in zip(common, iso) if r]
        R.add("S5", "isolated sensor #26", INFO,
              value=f"abstain {np.mean(P['AG'][iso] == 'C6'):.2f} vs others {np.mean(P['AG'][~iso] == 'C6'):.2f}",
              criterion="spatial claims = 0; abstain more", n=len(ag_iso), note="spatial-claim check: see per_case")
    else:
        R.add("S5", "isolated sensor #26", NOT_RUN, note="no case on sensor 26 in the sample")
    early = []
    for e in common:
        r = cx.ep.loc[e]
        if r.label == "C3":
            inj = cx.log.loc[int(r.inj_id)]
            early.append(int(r.t_decide) < inj.start + (inj.end - inj.start) / 3)
        else:
            early.append(False)
    early = np.array(early)
    d = rate(early, lambda p, l: p == "C0")
    R.add("S6", "early drift: false C0 rate", (PASS if d["AG"] < d.get("XGB", np.inf) else FAIL) if early.any() else NOT_RUN,
          value=show(d), criterion="AG lower than XGB", n=int(early.sum()))
    R.add("S7", "faulty neighbour", NOT_RUN, note="robustness set skipped (reduced scope)")
    R.add("S8", "unseen severities", NOT_RUN, note="robustness set skipped (reduced scope)")
    z = cases.set_index("episode_id").loc[common, "deviation.z_now"].to_numpy(float)
    s9 = (labels == "NOFAULT") & (z < -6)
    R.add("S9", "real big slowdowns", NOT_RUN if not s9.any() else INFO,
          value=f"{int(s9.sum())} cases; actions scored in R1", n=int(s9.sum()))


def recovery(R, runs, common, args):
    summ = {}
    for k, df in runs.items():
        s, per = score_recovery(df.loc[common].reset_index(), seed=args.seed)
        summ[k] = (s, per)
    s, per = summ["AG"]
    hidden = per[per.true.isin(["C5", "NOFAULT"]) & per.action_final.isin(["Estimate", "Ignore"])]
    R.add("R1", "never hide a real traffic change", PASS if len(hidden) == 0 else FAIL,
          value=f"{len(hidden)} cases" + (f" (episodes {list(hidden.episode_id)})" if len(hidden) else ""),
          criterion="0 cases (safety requirement)", n=int(per.true.isin(["C5", "NOFAULT"]).sum()))
    orc = oracle_recovery(args.seed, args.split, episode_ids=common)
    ue = s["unnecessary_exclusion_rate"] or 0.0
    ue_oracle = 0.0      # the oracle policy Keeps every C0/C5/no-fault case (ORACLE_ACTION), so its rate is 0
    R.add("R2", "unnecessary exclusions", PASS if (ue <= 0.02 and ue <= ue_oracle) else FAIL,
          value=f"AG {ue:.3f}; oracle {ue_oracle:.3f}", criterion="≤ 0.02 and ≤ oracle reference")
    est = per[(per.action_final == "Estimate") & per.mae_corrupted.notna()]
    if len(est):
        o = orc.set_index("episode_id")
        prof = o.loc[est.episode_id, "profile_mae_corrupted"].to_numpy(float)
        mae = est.mae_corrupted.to_numpy(float)
        m = np.isfinite(prof) & np.isfinite(mae)
        p, lo, hi = paired_diff(lambda i: mae[m][i].mean() - prof[m][i].mean(), int(m.sum()))
        R.add("R3", "estimates beat normal-speed fill", PASS if ci_excludes_zero(lo, hi, -1) else FAIL,
              value=f"MAE AG {mae[m].mean():.2f} vs profile {prof[m].mean():.2f} mph; Δ {fmt_ci(p, lo, hi, 2)}",
              criterion="AG lower, CI excludes 0", n=int(m.sum()))
    else:
        R.add("R3", "estimates beat normal-speed fill", NOT_RUN, note="AG made no estimates on sensor faults")
    full = oracle_recovery(args.seed, args.split)
    acc = full[full.est_mae_corrupted.notna()]
    a, r = acc[acc.accepted].est_mae_corrupted.mean(), acc[~acc.accepted].est_mae_corrupted.mean()
    R.add("R4", "safety check blocks bad estimates", PASS if (np.isfinite(r) and r > 2 * a) else FAIL,
          value=f"rejected MAE {r:.2f} vs accepted {a:.2f} mph", criterion="rejected > 2× accepted",
          n=len(acc), note=f"oracle labels, full {args.split} split (no LLM)")
    vals, okk = [], True
    for k in ("AG", "FX", "SA"):
        if k in summ:
            vals.append(f"{k} strict {summ[k][0]['action_accuracy']} / consistent {summ[k][0]['action_accuracy_consistent']}")
    for k in ("FX", "SA"):
        if k in summ:
            okk &= summ["AG"][0]["action_accuracy"] >= summ[k][0]["action_accuracy"]
    R.add("R5", "right action", (PASS if okk else FAIL) if len(summ) > 1 else NOT_RUN, value="; ".join(vals),
          criterion="AG ≥ FX and ≥ SA (strict)", n=len(common))


def cost(R, runs):
    for k, df in runs.items():
        R.add(f"C1/C2 {k}", "cost per case", INFO,
              value=f"LLM calls {df.n_llm_calls.mean():.2f}, tools {df.n_tools.mean():.2f}, "
                    f"latency {df.latency_s.mean():.1f}s", n=len(df), note="tokens: outputs/llm_cache.sqlite")
    R.add("C3", "small local model", NOT_RUN, note="skipped (reduced scope)")


def summary_table(P, labels, runs, out_dir):
    rows = []
    for k, p in P.items():
        ans = p != "C6"
        rows.append({"method": k, "coverage": round(ans.mean(), 3),
                     "selective_acc": round(B.is_correct(labels[ans], p[ans]).mean(), 3) if ans.any() else np.nan,
                     "accuracy_all (C6=wrong)": round(ok_vec(labels, p).mean(), 3),
                     "macro_f1 (C6=miss)": round(macro_f1(labels, p), 3)})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "methods.csv", index=False)
    print("\n" + df.to_string(index=False))


def finish(R, out_dir):
    df = R.df()
    df.to_csv(out_dir / "results.csv", index=False)
    md = ["# Pre-registered tests: results", "",
          "Generated by scripts/check_hypotheses.py. NOT RUN = inputs missing (reduced scope); "
          "REPORT = reported, not pass/fail.", "",
          "| id | test | status | value | criterion | n | note |", "|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        md.append(f"| {r.id} | {r.test} | **{r.status}** | {r.value} | {r.criterion} | {r.n} | {r.note} |")
    counts = df.status.value_counts().to_dict()
    md += ["", f"Totals: {counts}"]
    (out_dir / "results.md").write_text("\n".join(md), encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_colwidth", 120):
        print(df[["id", "status", "value", "n"]].to_string(index=False))
    print(f"\nTotals: {counts}\nsaved {out_dir / 'results.md'}")


if __name__ == "__main__":
    main()
