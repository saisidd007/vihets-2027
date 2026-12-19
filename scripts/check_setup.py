"""Check that this computer is ready to run the agents.

Usage:
  python scripts/check_setup.py                         # checks Groq setup
  python scripts/check_setup.py --backend ollama --model qwen2.5:7b

Prints OK / PROBLEM for each item and what to do about problems. Makes at most one tiny LLM call.
"""
import argparse
import importlib
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ok_all = True


def report(ok: bool, what: str, fix: str = ""):
    global ok_all
    ok_all &= ok
    print(("OK      " if ok else "PROBLEM ") + what + ("" if ok or not fix else f"\n        -> {fix}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["groq", "ollama"], default=None,
                    help="default: Ollama if an Ollama setting is in .env/environment, else Groq")
    ap.add_argument("--model", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from forensics.llm import choose_backend, _setting
    args.backend = args.backend or choose_backend()
    print(f"Backend: {args.backend}")

    print(f"Python {sys.version.split()[0]}")
    report(sys.version_info >= (3, 10), "Python 3.10 or newer", "install Python 3.10+")
    pkgs = ["numpy", "pandas", "scipy", "sklearn", "tables", "langgraph", "langchain_core",
            "langchain_groq" if args.backend == "groq" else "langchain_ollama"]
    for p in pkgs:
        try:
            importlib.import_module(p)
            report(True, f"package {p}")
        except ImportError:
            report(False, f"package {p}", "pip install -r requirements.txt")

    d = ROOT / "data" / "processed" / f"seed{args.seed}"
    for f in [ROOT / "data/raw/metr-la.h5", ROOT / "data/raw/adj_mx.pkl", ROOT / "data/raw/distances_la_2012.csv",
              d / "corrupted.npy", d / "episodes.csv", d / "features.csv.gz", d / "reference.pkl",
              d / "confidence.pkl", d / "fewshot.txt"]:
        report(f.exists(), f"file {f.relative_to(ROOT)}", "copy this file from the main project folder")
    samples = list((ROOT / "outputs" / "runs").glob("sample_*.csv"))
    report(bool(samples), "episode sample files in outputs/runs (so everyone runs the same cases)",
           "copy outputs/runs/sample_*.csv from the main project folder")

    if args.backend == "ollama":
        host = _setting("OLLAMA_HOST") or "http://localhost:11434"
        model = args.model or _setting("OLLAMA_MODEL") or "qwen2.5:7b"
        try:
            tags = json.load(urllib.request.urlopen(f"{host}/api/tags", timeout=5))
            names = [m["name"] for m in tags.get("models", [])]
            report(True, f"Ollama is running at {host}")
            have = model in names or f"{model}:latest" in names
            report(have, f"model {model} is downloaded (have: {', '.join(names) or 'none'})",
                   f"run:  ollama pull {model}")
        except Exception as e:
            report(False, f"Ollama reachable at {host} ({e})", "install Ollama and start it (ollama serve)")
            return finish()
    else:
        from forensics.llm import _load_key
        report(bool(_load_key()), "GROQ_API_KEY found (environment or .env)",
               "create a .env file with GROQ_API_KEY=... (never share this file)")

    if ok_all:
        from forensics.llm import make_llm
        from forensics.agents import adjudicator_system
        llm = make_llm(args.backend, args.model)
        fs = (d / "fewshot.txt").read_text(encoding="utf-8")
        print(f"approx. adjudicator prompt size: {len(adjudicator_system(4, True, fs)) / 3.6:.0f} tokens")
        try:
            out = llm.chat_json([{"role": "system", "content": "Reply with JSON only."},
                                 {"role": "user", "content": 'Reply exactly {"ready": true}'}], max_tokens=200)
            report(out.get("ready") is True, f"test call to {llm.model} returned JSON: {out}")
        except Exception as e:
            report(False, f"test call to {llm.model}: {e}")
    finish()


def finish():
    print("\nALL GOOD - ready to run." if ok_all else "\nFix the PROBLEM lines above, then run this check again.")


if __name__ == "__main__":
    main()
