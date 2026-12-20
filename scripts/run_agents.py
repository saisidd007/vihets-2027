"""Step 5b/6: run one agent variant on a fixed, balanced sample of TEST episodes.

Usage examples:
  python scripts/run_agents.py --variant adaptive --budget 4 --per-class 20
  python scripts/run_agents.py --variant fixed    --budget 4 --per-class 20
  python scripts/run_agents.py --variant single   --budget 4 --per-class 20

All variants with the same --per-class/--seed use exactly the same episodes.
Results are appended to outputs/runs/<variant>_b<budget>_s<seed>_n<per-class>.jsonl;
re-running skips episodes already done (safe to stop and resume).
"""
import argparse
import os
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics import config as C  # noqa: E402
from forensics.agents import Investigator, VariantConfig, result_to_dict  # noqa: E402
from forensics.data import load_dataset  # noqa: E402
from forensics.llm import make_llm, choose_backend, DailyLimitReached, LLMError  # noqa: E402
from forensics.recovery import ExclusionRegistry  # noqa: E402
from forensics.tools import CausalView, ToolContext  # noqa: E402

VARIANTS = {
    "adaptive": dict(policy="adaptive"),
    "adaptive_direct": dict(policy="adaptive", specialists=False),
    "fixed": dict(policy="fixed"),
    "single": dict(policy="single", gate=False, verify=False),
    "single_gated": dict(policy="single"),
    "adaptive_noverify": dict(policy="adaptive", verify=False),
    "adaptive_nogate": dict(policy="adaptive", gate=False),
    "adaptive_neither": dict(policy="adaptive", gate=False, verify=False),
}
LABELS = ["C1", "C2", "C3", "C4", "C5", "NOFAULT"]


SEEN_TEST = C.OUTPUTS / "runs" / "test_episodes_seen_during_development.txt"


def sample_episodes(d: Path, per_class: int, seed: int, split: str) -> pd.DataFrame:
    """Balanced sample. Test episodes looked at during prompt development are never reused."""
    path = C.OUTPUTS / "runs" / f"sample_{split}_s{seed}_n{per_class}.csv"
    ep = pd.read_csv(d / "episodes.csv")
    if path.exists():
        s = pd.read_csv(path)
        cur = ep.set_index("episode_id")
        same = s.episode_id.isin(cur.index).all() and (
            cur.loc[s.episode_id, ["sensor", "t_decide", "label"]].values == s[["sensor", "t_decide", "label"]].values
        ).all()
        if not same:
            raise SystemExit(f"{path.name} does not match the current benchmark (it was rebuilt). "
                             "Move the old sample and runs away, then run again.")
        return s
    feats = pd.read_csv(d / "features.csv.gz", usecols=["episode_id"])
    ep = ep[(ep.split == split) & ep.episode_id.isin(feats.episode_id)]
    if split == "test" and SEEN_TEST.exists():
        seen = {int(x) for x in SEEN_TEST.read_text().split()}
        ep = ep[~ep.episode_id.isin(seen)]
    parts = [ep[ep.label == lab].sample(min(per_class, (ep.label == lab).sum()), random_state=seed)
             for lab in LABELS]
    s = pd.concat(parts).sort_values("t_decide")
    path.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(path, index=False)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS), required=True)
    ap.add_argument("--budget", type=int, default=4)
    ap.add_argument("--per-class", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", choices=["groq", "ollama"], default=None,
                    help="default: Ollama if an Ollama setting is in .env/environment, else Groq")
    ap.add_argument("--model", default=None, help="default: openai/gpt-oss-120b (groq), qwen2.5:7b (ollama)")
    ap.add_argument("--limit", type=int, default=None, help="stop after this many new episodes")
    ap.add_argument("--split", choices=["val", "test"], default="val",
                    help="val for prompt development; test only for final experiments")
    ap.add_argument("--tag", default="", help="suffix for the output file, e.g. prompt version")
    args = ap.parse_args()

    d = C.DATA_PROCESSED / f"seed{args.seed}"
    ds = load_dataset()
    Xc = np.load(d / "corrupted.npy")
    with open(d / "reference.pkl", "rb") as f:
        ref = pickle.load(f)
    with open(d / "confidence.pkl", "rb") as f:
        conf = pickle.load(f)
    fewshot = (d / "fewshot.txt").read_text(encoding="utf-8")

    sample = sample_episodes(d, args.per_class, args.seed, args.split)
    tag = f"_{args.tag}" if args.tag else ""
    mtag = "" if args.backend == "groq" else "_" + args.model.replace(":", "-").replace("/", "-")
    out = C.OUTPUTS / "runs" / (f"{args.split}_{args.variant}_b{args.budget}_s{args.seed}_n{args.per_class}"
                                f"{tag}{mtag}.jsonl")
    done = set()
    if out.exists():
        done = {json.loads(l)["episode_id"] for l in out.read_text().splitlines() if l.strip()}

    cfg = VariantConfig(name=args.variant, budget=args.budget, **VARIANTS[args.variant])
    args.backend = args.backend or choose_backend()
    llm = make_llm(args.backend, args.model)
    args.model = llm.model
    inv = Investigator(llm, conf, cfg, fewshot=fewshot, registry=ExclusionRegistry())
    print(f"{args.variant}: {len(sample)} episodes, {len(done)} already done, model {args.model}")

    n_new, t0 = 0, time.time()
    with open(out, "a", encoding="utf-8") as f:
        for ep in sample.itertuples():
            if ep.episode_id in done:
                continue
            ctx = ToolContext(CausalView(Xc, ds.timestamps, int(ep.t_decide)), ds.net, ref)
            try:
                r = inv.investigate(ep, ctx, str(ds.timestamps[int(ep.t_decide)]))
            except DailyLimitReached as e:
                print(f"STOPPED: {e}. Re-run the same command later to resume.")
                break
            except LLMError as e:
                print(f"STOPPED on episode {ep.episode_id}: {e}")
                break
            rec = result_to_dict(r)
            rec.update(model=args.model, backend=args.backend, budget=args.budget)
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            n_new += 1
            print(f"[{n_new}] ep {ep.episode_id} pred={r.pred} tools={r.tools_used} "
                  f"action={r.action_final} llm_calls={r.n_llm_calls}", flush=True)
            if args.limit and n_new >= args.limit:
                break
    print(f"done {n_new} episodes in {time.time() - t0:.0f}s; LLM stats {llm.stats}")


if __name__ == "__main__":
    main()
