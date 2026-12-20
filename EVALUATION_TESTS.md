# Evaluation test cases: does our agent beat the baselines?

*Written 19 Dec 2026, **before** any final run on the test split.*

## 0. Ground rules (read first)

These tests are **pre-registered**: the tests, metrics and pass criteria are fixed **now**, before
the final test-split runs. A test passes **only if the agent really is better**. If a test fails, we
report it in the paper as it is. Changing a test after seeing results is not allowed (if it ever has
to change, we record why in Section 7).

| Rule | Why |
|---|---|
| Prompts, thresholds and settings are tuned on **train/val only** | Tuning on test would inflate results |
| The final prompt version is **frozen** (git commit hash recorded) before test runs | So results can be reproduced |
| Every method is run on **the same test cases** (`outputs/runs/sample_test_*.csv`) | Fair comparison |
| The 5 test cases seen during development are excluded | They were looked at while tuning |
| Agentic variants use the **same LLM, tools, prompts and budget** (brief §11.5) | Only the decision procedure differs |
| Results over **3 benchmark seeds** (0, 1, 2) with **95% bootstrap confidence intervals** (brief §11.4) | One random draw is not enough |
| "Better" means the 95% CI of the **paired difference** excludes 0 (paired bootstrap over cases, 2,000 resamples), or McNemar's test p < 0.05 for paired right/wrong outcomes | Avoids claiming wins that are just noise |

### Methods being compared

| ID | Method | Uses LLM |
|---|---|---|
| **AG** | **Proposed:** adaptive multi-agent, evidence-based confidence, claim verifier, abstention | yes |
| FX | Fixed multi-agent: same agents, tools in a fixed order | yes |
| SA | Single agent (ReAct), no verifier or abstention | yes |
| SA+ | Single agent with verifier and abstention (isolates "adaptive multi-agent" from "safety net") | yes |
| RZ, HF, CP | Robust z-score, Hampel filter, change-point (CUSUM) rules | no |
| IF, OCSVM | Isolation Forest, One-Class SVM | no |
| RF, XGB | Random Forest, XGBoost, using **all 7 tools' features** | no |
| FX-k | Fixed rule pipeline with the first k tools (k = 1…7) | no |

### What we honestly expect (so nobody is surprised later)

- On **plain accuracy with all evidence**, XGBoost is a **very strong** competitor: on validation it
  already reaches about 92% with all 7 tools, and our agent's final answer must agree with the
  evidence-based confidence model. **We do not pre-register "AG beats XGB on accuracy with all tools".**
- Where the agent **can** win: **(1)** equal or better accuracy with **fewer tool calls** (efficiency),
  **(2)** **verified explanations** with no unsupported claims, **(3)** **safer decisions**
  (abstaining instead of guessing; never hiding a real jam), **(4)** **hard cases** where choosing
  the right evidence matters.
- The paper's claim is built on these, in line with brief §12: *"the contribution is the diagnostic
  and decision-making methodology, not merely the use of multiple LLM agents."*

---

## A. Validity tests: must ALL pass, otherwise no result counts

| ID | Test | Pass criterion | Where |
|---|---|---|---|
| V1 | No method can see the future | Scrambling all data after decision time changes no tool output | `tests/test_tools.py` ✅ exists |
| V2 | No method sees the answer log or the clean original | Code check: only `corrupted.npy` and causal views are loaded in agents and baselines | code review + test |
| V3 | Fake faults are only where the answer log says | `tests/test_faults.py` ✅ exists |
| V4 | Claim checker catches false or invented claims | `tests/test_agents.py` ✅ exists |
| V5 | Same cases for every method | All run files for a comparison contain identical `episode_id` sets | `check_hypotheses` script |
| V6 | Same budget | No AG/FX/SA run uses more than `budget` tools in any case | `check_hypotheses` script |
| V7 | Test split untouched during tuning | Prompt/threshold changes after the freeze commit = 0; dev runs only on `val` | git history |
| V8 | Frozen version recorded | Commit hash stored with every final run | run files |

---

## B. Hypothesis tests

### H1: history + neighbours beat either alone (no LLM needed)

| ID | Test | Data | Metric | Pass criterion |
|---|---|---|---|---|
| H1-1 | Combined vs temporal-only | RF and XGB, test split, seeds 0–2 | Macro-F1 (C0–C5) | Combined > temporal-only, paired CI excludes 0, for **both** RF and XGB |
| H1-2 | Combined vs spatial-only | same | Macro-F1 | Combined > spatial-only, CI excludes 0, both models |
| H1-3 | Jam-vs-fault discrimination | C5 vs {C1, C3} cases only | F1 of C5 | Combined > temporal-only. This is the core "is it a jam or a broken sensor?" claim |

### H2: adaptive agents beat fixed pipelines

| ID | Test | Data | Metric | Pass criterion |
|---|---|---|---|---|
| H2-1 | **AG vs FX at equal budget** | Same test cases, budgets k = 2, 3, 4 | Selective accuracy at matched coverage, and AURC (area under the risk–coverage curve; lower is better) | AG has lower AURC at **≥ 2 of 3** budgets, CI excludes 0 |
| H2-2 | **AG vs FX-k (rule pipeline) on the budget curve** | k = 1…7 | Macro-F1 vs number of tools | AG reaches FX-7's macro-F1 (within 2 points) using **fewer mean tools** than 7 |
| H2-3 | AG vs SA (single ReAct agent) | same cases, budget 4 | Macro-F1 on answered cases, and unsupported-claim rate before verification | AG higher macro-F1 **or** lower unsupported-claim rate, with the other not significantly worse |
| H2-4 | AG vs SA+ (single agent **with** verifier + abstention) | same | AURC | AG lower AURC: isolates the benefit of the **multi-agent, adaptive** design from the safety net |
| H2-5 | **Efficiency** | AG vs FX at the same coverage | Mean tool calls per confident decision | AG uses fewer tools, CI excludes 0 |
| H2-6 | Adaptive tool choice is sensible | AG runs | Share of cases where the first tool requested matches the monitor's detector (e.g. missing → `missing` tool) | ≥ 80% (a sanity check, not a headline claim) |

### H3: verification and abstention reduce unsupported decisions

| ID | Test | Data | Metric | Pass criterion |
|---|---|---|---|---|
| H3-1 | Verifier removes unsupported claims | AG vs AG-without-verifier | Unsupported claims in **accepted** decisions | AG = **0%** (by construction), and the no-verifier variant > 0%, so the verifier is actually doing work |
| H3-2 | Abstention lowers error | AG vs AG-without-abstention | Error rate on answered cases | AG lower, CI excludes 0, with coverage ≥ 60% |
| H3-3 | Abstention is targeted | AG | "I don't know" rate on hard subsets (S1, S5) vs easy cases | Rate on hard subsets ≥ 2× rate on easy cases |
| H3-4 | Confidence is calibrated | AG final confidence | ECE (expected calibration error), Brier score | ECE ≤ 0.05; Brier ≤ the uncalibrated model's |
| H3-5 | Explanations are sound (human check) | 50 random AG reports, reviewed by a person blind to the method | % reports whose explanation is judged correct and supported | ≥ 80% (brief §11.6) |

---

## C. Scenario tests: the hard cases where reasoning should matter

Each scenario is a **subset of test cases** defined by rules that use the answer log, **only for
selecting and scoring** (methods never see it). All methods are scored on the same subset.

| ID | Scenario | How the subset is chosen | What "good" looks like | Metric | Pass criterion (AG vs best non-LLM baseline and vs FX) |
|---|---|---|---|---|---|
| S1 | **Jam start** (only the first sensor has slowed so far) | Jam cases on the seed sensor (60 events in test, seed 0) | Don't call it a broken sensor: answer C5 or "I don't know" | **False-fault rate** (C1–C4 given) | AG lower than RF/XGB and FX |
| S2 | **Jam spreading** (neighbours already slowed) | Jam cases on non-seed sensors | Answer C5 | C5 recall | AG ≥ XGB − 2 points (no worse) |
| S3 | **Night-time steady speeds** (free flow looks "stuck") | No-fault alerts 00:00–05:00 (1,087 in test, seed 0) | Don't call it stuck | False C2 rate | AG ≤ RF/XGB |
| S4 | **Dropout already over** at decision time | C4 cases whose dropout ended before the decision | Still answer C4 (explain the alert, not "now") | C4 recall on this subset | AG ≥ 80% (this was the first prompt bug, now a regression test) |
| S5 | **Sensor with no neighbours** | Cases on the isolated sensor (#26; 108 test cases, seed 0) | Never claim neighbour evidence; abstain more | Spatial-claim rate (must be 0) and abstention rate | Spatial claims = 0; abstention rate higher than on other sensors |
| S6 | **Early drift** (bias still small) | C3 cases in the first third of the drift | Abstain rather than say "normal" | False-C0 rate | AG lower than XGB |
| S7 | **Faulty neighbour** (two sensors broken at once) | Needs the robustness benchmark (two faulty neighbours; brief §8.3 stage 5) **– to be built** | Trust-weighted neighbour evidence still works | Macro-F1 | AG drops less than XGB from the normal set (smaller degradation) |
| S8 | **Unseen severities** (spikes 10–20 mph, slower drifts) | Robustness benchmark with new severity ranges **– to be built** | Abstain more, not guess wrong | AURC | AG lower AURC than XGB |
| S9 | **Real (unfaked) big slowdowns** | No-fault alerts with deviation z < −6 | Answer C0/C5 and **Keep**; never Ignore or Estimate | Wrong-action rate | AG = 0 hidden jams; lower wrong-action rate than baselines |

---

## D. Recovery tests

| ID | Test | Metric | Pass criterion |
|---|---|---|---|
| R1 | **Never hide a real traffic change** | Cases with true C5 or no-fault where the final action is Estimate or Ignore | **0 cases**: a hard requirement, any failure is reported as a safety failure |
| R2 | Don't drop healthy sensors | Unnecessary exclusion rate (Ignore on C0/C5/no-fault) | AG ≤ 2%, and ≤ the "oracle label + same rules" reference |
| R3 | Good estimates | Reconstruction MAE vs original clean values | AG's accepted estimates beat "fill with normal speed" (paired, CI excludes 0) |
| R4 | Safety check blocks bad estimates | MAE of estimates the back-test rejected vs accepted | Rejected MAE > 2× accepted MAE (already seen: ~10 vs ~2 mph) |
| R5 | Right action | Action correctness (strict, and "Flag counts as correct when abstaining") | AG ≥ FX and ≥ SA |

---

## E. Cost and practicality (reported, not pass/fail)

| ID | What | Metric |
|---|---|---|
| C1 | LLM cost | LLM calls, prompt and completion tokens per case |
| C2 | Speed | Seconds per case (Groq; local model) |
| C3 | Model size | Same tests with a small local model (Ollama) to see how much depends on the big model |

---

## 5. How results will be reported

- **One summary table:** every test ID → value for AG and each comparison method, 95% CI, PASS/FAIL.
- **Plots:** risk–coverage curves (H2-1, H3-2); accuracy vs number of tools (H2-2); confusion matrices.
- **Failures are reported with the same prominence as passes.**

## 6. What still has to be built to run all of this

| Item | Needed for | Status |
|---|---|---|
| `scripts/check_hypotheses.py`: reads all run files, computes every metric above, prints the PASS/FAIL table | everything | done (20 Dec) |
| Robustness benchmark: faulty neighbours, unseen severities, fault combinations | S7, S8 | to do |
| Variants `adaptive_noverify`, `adaptive_nogate`, `single_gated` at budgets 2/3/4 | H2, H3 | code exists; runs to do |
| Human review sheet for 50 reports | H3-5 | to do |
| Paid Groq tier, or local model runs, for enough LLM cases | all LLM tests | free tier ≈ 20–25 cases/day |

## 7. Changes to this plan

*(Any change after 19 Dec 2026 is logged here with the date and reason.)*

### 20 Dec 2026: reduced scope (decided before any test-split run)
Reason: limited time and the free Groq quota (100 requests/day per account).
- **Sample size:** 60 test cases (10 per class, `outputs/runs/sample_test_s0_n10.csv`, seed 0), not 120.
  Small subsets (S1–S6, S9) may have few or no cases; they are reported with their n, or as NOT RUN.
- **Ablations by replay, not separate runs:** "no claim check", "no confidence gate" and "neither" are
  re-scored from the saved AG transcripts (rules in `scripts/check_hypotheses.py`, docstring). This is
  an approximation: a real run without the checks could have taken a different path after the point
  where the check fired. Used for H3-1 and H3-2.
- **Budgets:** only budget 4 is run. H2-1 needs ≥ 2 budgets to pass, so it is reported as FAIL/NOT RUN
  unless budgets 2 or 3 are added later; the criterion is not changed.
- **Not run:** SA+ (H2-4), robustness set (S7, S8), small local model (C3), human check (H3-5).
- **H1 statistics:** seeds 0–2 are pooled with a paired bootstrap stratified by seed; per-seed values
  are printed too.
- **H2-2:** the fixed rule pipeline FX-k is scored on the same 60 cases; AG's abstentions count as
  misses in its macro-F1 (conservative for AG).
- **LLM runs actually made (decided 20 Dec, morning):** AG (`adaptive_direct`, budget 4) and FX (`fixed`,
  budget 4) on the 60 test cases. SA was not run, so H2-3 is NOT RUN. The code was not committed before the
  runs (records carry commit 2115ab3 + uncommitted changes), so V8 is reported as FAIL.
- All test IDs, metrics and pass thresholds are otherwise unchanged.

### 20 Dec 2026 (afternoon): PEMS-BAY replication
- Same code, prompts (p4), benchmark settings, sample rule (10 per class, seed 0, budget 4) and pass criteria as METR-LA; nothing tuned on PEMS-BAY. Run with `FORENSICS_DATASET=pems-bay` (outputs in `outputs/pems-bay/`, data in `data/processed/pems-bay/`).
- Road graph: DCRNN `distances_bay_2017.csv`; adjacency rebuilt with DCRNN's gen_adj_mx rule (equal to `adj_mx_bay.pkl` within 1e-7).
- Evidence model and few-shot examples retrained on PEMS-BAY train by the same script (replication, not transfer).
- Result: 13 PASS / 10 FAIL / 7 NOT RUN / 10 REPORT. H1-1 and H2-2 pass on METR-LA but FAIL on PEMS-BAY; S4/S6 differ (tiny subsets). Gate threshold not changed after seeing results.
- Fixed-pipeline run was resumed several times (Groq per-minute and daily limits); 60 unique cases, no duplicates.
