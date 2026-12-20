"""Step 5b/6: run one agent variant on a fixed, balanced sample of TEST episodes.

Usage examples:
  python scripts/run_agents.py --variant adaptive --budget 4 --per-class 20
  python scripts/run_agents.py --variant fixed    --budget 4 --per-class 20
  python scripts/run_agents.py --variant single   --budget 4 --per-class 20

All variants with the same --per-class/--seed use exactly the same episodes.
Results are appended to outputs/runs/<variant>_b<budget>_s<seed>_n<per-class>.jsonl;
re-running skips episodes already done (safe to stop and resume).

Parallel keys (free Groq accounts): put GROQ_API_KEYS=key1,key2,key3 in .env, then e.g.
  python scripts/run_agents.py --variant adaptive_direct --split test --per-class 10 --workers 3
Each worker uses its own key; when a key's daily limit is used up the worker takes the next
unused key, so 6 keys with --workers 3 run 3 at a time and then continue on the other 3.
Results do not depend on the number of workers (temperature 0, one episode = one record), except
for the shared exclusion registry (cap on ignored sensors per neighbourhood, 3 h window), which
can only matter if two sampled episodes are within 3 h in the same neighbourhood.
"""
import argparse
import json
import pickle
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics import config as C  # noqa: E402
from forensics.agents import Investigator, VariantConfig, result_to_dict  # noqa: E402
from forensics.data import load_dataset  # noqa: E402
from forensics.llm import (make_llm, choose_backend, groq_keys, key_label, KeyPool,  # noqa: E402
                           DailyLimitReached, LLMError)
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


def git_version() -> dict:
    """Commit hash of the code/prompts used (V8). 'dirty' = uncommitted changes in src/ or scripts/."""
    import subprocess
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=C.ROOT, capture_output=True, text=True).stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts"], cwd=C.ROOT,
                            capture_output=True, text=True).stdout.strip()
        return {"git_commit": h or None, "git_dirty": bool(st)}
    except Exception:
        return {"git_commit": None, "git_dirty": None}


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
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel workers (Groq: one key each, from GROQ_API_KEYS / GROQ_API_KEY_2..; "
                         "a worker whose key hits the daily limit takes the next unused key)")
    ap.add_argument("--keys", default=None,
                    help="use only these Groq keys, by number in .env order (1 = GROQ_API_KEY), e.g. 7,8,9; "
                         "lets two runs share the keys without competing")
    ap.add_argument("--dry-run", action="store_true", help="only show the sample, keys and what is left to do")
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
    args.backend = args.backend or choose_backend()
    tag = f"_{args.tag}" if args.tag else ""
    mtag = "" if args.backend == "groq" else "_" + (args.model or "default").replace(":", "-").replace("/", "-")
    out = C.OUTPUTS / "runs" / (f"{args.split}_{args.variant}_b{args.budget}_s{args.seed}_n{args.per_class}"
                                f"{tag}{mtag}.jsonl")
    done = set()
    if out.exists():
        done = {json.loads(l)["episode_id"] for l in out.read_text().splitlines() if l.strip()}
    todo = [ep for ep in sample.itertuples() if ep.episode_id not in done]
    if args.limit:
        todo = todo[:args.limit]

    keys = groq_keys() if args.backend == "groq" else []
    if keys and args.keys:
        want = [int(k) for k in args.keys.split(",") if k.strip()]
        keys = [keys[k - 1] for k in want if 1 <= k <= len(keys)]
        print(f"using only key numbers {want} (logged below as key#1..{len(keys)} of this run)")
    n_workers = max(1, args.workers)
    if args.backend == "groq":
        if not keys:
            raise SystemExit("no Groq key: set GROQ_API_KEY (or GROQ_API_KEYS=k1,k2,...) in .env")
        n_workers = min(n_workers, len(keys))
    n_workers = max(1, min(n_workers, len(todo) or 1))
    print(f"{args.variant}: {len(sample)} episodes, {len(done)} already done, {len(todo)} to do -> {out.name}")
    print(f"backend {args.backend}; {len(keys)} Groq key(s) available; {n_workers} worker(s)")
    if args.dry_run or not todo:
        return

    cfg = VariantConfig(name=args.variant, budget=args.budget, **VARIANTS[args.variant])
    pool = KeyPool(keys) if keys else None
    registry = ExclusionRegistry()      # shared, as in a sequential run (see note in the docstring)
    version = git_version()
    if version["git_dirty"]:
        print("WARNING: src/ or scripts/ has uncommitted changes; commit before final runs (V8).")
    todo_q: queue.Queue = queue.Queue()
    for ep in todo:                      # in t_decide order
        todo_q.put(ep)
    write_lock, counter = threading.Lock(), {"n": 0}
    stop = threading.Event()
    stats, model_name = [], {}
    t0 = time.time()

    def worker(wid: int, f):
        key_i, key = (None, None)
        if pool:
            got = pool.take()
            if got is None:
                return
            key_i, key = got
        llm = make_llm(args.backend, args.model, api_key=key) if key else make_llm(args.backend, args.model)
        model_name["m"] = llm.model
        stats.append(llm.stats)
        inv = Investigator(llm, conf, cfg, fewshot=fewshot, registry=registry)
        who = f"w{wid}" + (f"/{key_label(key_i)}" if key_i is not None else "")
        while not stop.is_set():
            try:
                ep = todo_q.get_nowait()
            except queue.Empty:
                return
            ctx = ToolContext(CausalView(Xc, ds.timestamps, int(ep.t_decide)), ds.net, ref)
            try:
                r = inv.investigate(ep, ctx, str(ds.timestamps[int(ep.t_decide)]))
            except (DailyLimitReached, LLMError) as e:
                key_problem = isinstance(e, DailyLimitReached) or (
                    pool is not None and any(s_ in str(e) for s_ in ("401", "403", "nvalid API", "rganization")))
                if not key_problem:
                    print(f"[{who}] STOPPED on episode {ep.episode_id}: {e}", flush=True)
                    stop.set()
                    return
                todo_q.put(ep)                       # give the episode back
                if pool:
                    pool.retire(key_i)
                    got = pool.take()
                    if got is not None:
                        print(f"[{who}] {key_label(key_i)} unusable ({str(e)[:60]}); switching to {key_label(got[0])}",
                              flush=True)
                        key_i, key = got
                        llm.set_key(key)
                        who = f"w{wid}/{key_label(key_i)}"
                        continue
                print(f"[{who}] STOPPED: {e}. No unused key left; re-run the same command later to resume.",
                      flush=True)
                return
            rec = result_to_dict(r)
            rec.update(model=llm.model, backend=args.backend, budget=args.budget, **version)
            with write_lock:
                f.write(json.dumps(rec, default=float) + "\n")
                f.flush()
                counter["n"] += 1
                print(f"[{counter['n']}/{len(todo)} {who}] ep {ep.episode_id} pred={r.pred} "
                      f"tools={r.tools_used} action={r.action_final} llm_calls={r.n_llm_calls}", flush=True)

    with open(out, "a", encoding="utf-8") as f:
        threads = [threading.Thread(target=worker, args=(w + 1, f), daemon=True) for w in range(n_workers)]
        for th in threads:
            th.start()
        try:
            for th in threads:
                while th.is_alive():
                    th.join(timeout=1)
        except KeyboardInterrupt:
            stop.set()
            print("interrupted: finishing the episodes in progress, then stopping (safe to resume)")
            for th in threads:
                th.join()
    tot = {k: round(sum(s_[k] for s_ in stats), 1) for k in (stats[0] if stats else {})}
    left = todo_q.qsize()
    print(f"done {counter['n']} episodes in {time.time() - t0:.0f}s ({left} left); "
          f"model {model_name.get('m')}; LLM stats {tot}")


if __name__ == "__main__":
    main()
