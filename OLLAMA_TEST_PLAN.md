# Ollama test plan (for the friend running the local model)

**Goal:** run the project's AI agents with a local model on your GPU (RTX 3050), so we can compare a
small local model with the large Groq model (`openai/gpt-oss-120b`) on **exactly the same cases**.

This plan has 3 phases. **Do Phase 0 and Phase 1 now.** Phase 2 comes later, when the project owner
says the prompts are final.

How to install everything (Python packages, Ollama, the model, the `.env` file) is explained in
**`FRIEND_SETUP.md`**. This file only says **what to run, what to expect and what to send back**.

---

## Before you start

| Item | Status |
|---|---|
| Code | From the project owner: GitHub (`git clone` / `git pull`) |
| Data | One zip from the project owner, unpacked into the `vihets` folder so that `data/raw/...` and `data/processed/seed0/...` exist |
| `.env` | **Your own file**, one line: `OLLAMA_MODEL=qwen2.5:7b` (or `qwen2.5:3b` if your GPU has only 4–6 GB). **Never** use or share the owner's `.env` |
| Model | `ollama pull qwen2.5:7b` (≈ 4.7 GB download) or `ollama pull qwen2.5:3b` (≈ 1.9 GB) |

Find your GPU memory: Task Manager → Performance → GPU → "Dedicated GPU memory", or `nvidia-smi`.

---

## Phase 0: setup check (≈ 10 minutes, do now)

Open a terminal in the `vihets` folder.

```
python scripts/check_setup.py
```

### Expected
- First line: `Backend: ollama`. If it says `groq`, your `.env` is missing or wrong.
- Every line starts with `OK`.
- An estimate like `approx. adjudicator prompt size: 2300 tokens`.
- A test call that returns `{'ready': True}`.
- Last line: `ALL GOOD - ready to run.`

### If something fails
- `PROBLEM` lines tell you what to do (install a package, copy a file, `ollama pull ...`, start Ollama).
- `Ollama reachable ... refused`: Ollama isn't running. Start the Ollama app, or run `ollama serve`
  in a separate terminal.
- The first test call can take 30–60 s while the model loads into GPU memory. That's normal.

### Send back
A screenshot or copy of the full output of `check_setup.py`.

---

## Phase 1: smoke test, 6 cases (≈ 15–30 minutes, do now)

This checks that the small model can follow the agent instructions (JSON replies, evidence requests,
checkable claims). It uses **validation** cases only, which are not the final test cases.

```
python scripts/run_agents.py --variant adaptive_direct --budget 4 --per-class 1 --split val --tag smoke
```

### What you'll see
One line per finished case, for example:
```
adaptive_direct: 6 episodes, 0 already done, model qwen2.5:7b
[1] ep 65400 pred=C2 tools=['flatline', 'neighbour_consensus'] action=Estimate llm_calls=4
...
done 6 episodes in 540s; LLM stats {...}
```
- `pred` = the system's answer: C0 normal, C1 spike, C2 stuck, C3 drift, C4 dropout, C5 traffic jam,
  **C6 = "I don't know"**
- `tools` = the evidence the agent chose to look at
- `action` = what it decided to do with the data (Keep / Flag / Estimate / Ignore)

### Expected
| Check | Expected | Worrying |
|---|---|---|
| All 6 cases finish | yes | the run stops with `STOPPED ... invalid JSON 3 times` or `filled the context window` |
| Time per case | roughly 1–3 min (4–6 model calls of ~5–20 s each on an RTX 3050) | more than 10 min per case: the model may be partly on the CPU (try the 3b model) |
| LLM calls per case | about 3–8 | always hitting 14 (the agent is going in circles) |
| Answers | some correct, some C6 "I don't know". Both are fine | every case C6, or every case the same label |

These timings are estimates. Report what you actually see.

You can stop with **Ctrl+C** at any time. Running the **same command again continues** where it
stopped, and nothing is lost.

### Optional: see the result
```
python scripts/summarize_run.py outputs/runs/val_adaptive_direct_b4_s0_n1_smoke_qwen2.5-7b.jsonl
```
(Use the actual file name from `outputs/runs/`.) This prints each case: true answer, the model's answer, tools used.

Or watch it in the browser: `streamlit run app/dashboard.py`, then open http://localhost:8501.

### Send back
1. The result file from `outputs/runs/` whose name ends in your model name
   (e.g. `val_adaptive_direct_b4_s0_n1_smoke_qwen2.5-7b.jsonl`)
2. The terminal output of the run (copy/paste or screenshot)
3. Your GPU model and GPU memory, and which model you used (7b or 3b)
4. Optional: `outputs/llm_cache.sqlite` (the log of every model call; useful for debugging)

---

## Phase 2: final runs (LATER, only when the project owner says so)

**Wait for the go-ahead.** The prompts are still being improved; results from an older version
can't be compared with the final Groq results.

When it's time:
1. Get the latest code: `git pull`
2. Re-check: `python scripts/check_setup.py` (expect `ALL GOOD`)
3. Run the commands the project owner sends you. They will look like:
   ```
   python scripts/run_agents.py --variant adaptive_direct --budget 4 --per-class 20 --split test
   python scripts/run_agents.py --variant fixed           --budget 4 --per-class 20 --split test
   python scripts/run_agents.py --variant single          --budget 4 --per-class 20 --split test
   ```
   Each is ~120 cases. Expect **several hours per command** on an RTX 3050; the commands can run
   overnight, and you can stop and resume anytime.
4. Send back every file in `outputs/runs/` ending in your model name.

### Important for a fair comparison
- Use the **same model** for all Phase 2 commands. Don't switch between 7b and 3b halfway.
- Don't edit any files (prompts, settings). If something breaks, report it instead of fixing it locally.
- Don't delete `outputs/runs/sample_*.csv`: it makes sure everyone runs the same cases.

---

## Quick troubleshooting

| Message | Meaning / fix |
|---|---|
| `Backend: groq` in check_setup | `.env` missing or has no `OLLAMA_MODEL=` line |
| `model ... is downloaded: PROBLEM` | run `ollama pull <model>` |
| `filled the context window` | add `OLLAMA_NUM_CTX=12288` to `.env` and run again |
| `invalid JSON 3 times` | the model struggles with the format. Report it; try the 7b model if you used 3b |
| Very slow, GPU not busy | in a terminal, `ollama ps` should show the model on GPU (100% GPU) |
| Anything else | send the full error text to the project owner |
