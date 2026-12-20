# VEHITS 2027 – Agentic Traffic Sensor Forensics
## Agreed Design Decisions

*Agreed on: 19 Dec 2026*
*Based on: `VEHITS_2027_Problem_Brief.pdf`*

---

## 1. The problem in one line

Build an AI "detective team" that looks at a strange traffic sensor reading, works out whether it's a **real traffic jam** or a **broken sensor**, explains why with evidence, and recommends what to do with the data.

---

## 2. Decisions

### D1. Test with fake faults (+ a small hand-checked set)
- The datasets have **no labels** saying which sensors were really broken.
- So we take clean data and **add faults ourselves** (on a copy; real sensors are untouched). Because we made the faults, we have an **answer sheet**.
- Fake faults are **only for testing**. In real use there are no fake faults and no answer sheet.
- We also **hand-check ~50–100 real cases** as a real-world sanity check.
- *Brief:* §7 ("controlled fault injection is necessary"), §8.1, §11.6.

### D2. Fault types we create
| Fault | Example (mph) | Answer label |
|---|---|---|
| Spike | 60, 61, **5**, 60, 62 | C1 |
| Stuck | 60, **55, 55, 55, 55** | C2 |
| Drift | 60, 58, 55, 51, 46 | C3 |
| Dropout | 60, 61, **—, —, —** | C4 |
| Real traffic jam (fake but realistic) | the sensor **and its neighbours** slow down | C5 |
| No fault | 60, 61, 59, 60, 62 | C0 |

### D3. Noise is SKIPPED
- The brief (§8.1) asks us to create "noise", but the answer list (§8.2, C0–C6) has **no noise label**.
- Decision: **don't create noise**.
- ⚠️ We must **explain this in the paper**. It's easy to add back later if the guide asks.

### D4. "I don't know" (C6) is allowed
- If the evidence is strong → give the answer. If it's weak or conflicting → say **"I don't know"**.
- "I don't know" is **not marked right or wrong**. We report:
  1. how often the AI answered
  2. how accurate it was on the cases it answered
- **Confidence comes from the evidence (maths checks), not from the LLM saying "I'm sure"**, because LLMs are bad at judging their own confidence.
- *Brief:* §3 (explicit abstention), §8.2 (C6), §10 (reliability).

### D5. Past data only, replayed in time order
- We use **saved past recordings** (METR-LA, later PEMS-BAY if time allows). No live data.
- The data is **replayed as if live**: when examining sensor 42 at 8:05, the AI only sees data **up to 8:05**. No peeking at the future.
- The AI **never sees** the answer sheet, the original clean data, or which sensor was broken.
- Data is split **by time** (older part for training, newer part for testing) **before** adding fake faults.
- *Brief:* §11.1, §11.2, §11.3, §11.7.

### D6. Leave out already-broken original data
- Some original data is already broken (e.g. METR-LA has many **0 mph** readings = real dropouts).
- If we tested there, the AI could be marked wrong for being right.
- Decision: **find these parts first and leave them out of testing.** Only use parts we're confident are clean.

### D7. Fake traffic jams must be realistic
- A real jam **starts at one sensor and spreads backwards** (against the traffic direction), reaching each sensor **a few minutes later**.
- We do **not** make all sensors drop at the same moment (unrealistic and too easy).
- This also tests a hard case: the **start of a jam**, where only one sensor has slowed so far. A good AI should say "I don't know yet" or wait.
- ⚠️ Fake jams are **simulated events, not verified real incidents** (brief §7).

### D8. How the system works (flow)
```
1. "Examine sensor 42"
2. TOOLS fetch facts (readings, stuck check, spike check, neighbours ...)
3. DIAGNOSIS agent (LLM + few-shot examples) reads the facts
      "Am I sure?" NO  → ask tools for MORE evidence → back to 2
                   YES → answer + reasons
4. VERIFIER re-checks every reason against the real data
      reasons true  → accepted
      reasons false → rejected → "I don't know" or retry
5. RECOVERY picks an action and runs safety checks
6. FINAL REPORT: answer + reasons + confidence + action
--- only during testing ---
7. Plain code compares the answer with the answer sheet → score
```
- **Tools are plain Python.** The LLM never does maths itself.
- **The LLM chooses which tool to call next.** That's what makes it an agent (brief §5.1).
- **All tool calls and outputs are logged** (brief §5.1).
- Scoring against the answer sheet uses **plain code, not an LLM**.
- Few-shot examples come from the **training part only**, never from test cases.

### D9. Recovery = 4 actions only (from the brief)
| Action (brief's word) | Changes the numbers? | Typical use |
|---|---|---|
| **Keep** (retaining) | No | Normal, or **real traffic jam** |
| **Flag** (flagging) | No, adds a warning | Unsure, drift, "I don't know" |
| **Estimate** (reconstructing) | Yes, replaces bad values with a guess from neighbours + the sensor's own past (same moment, **not** the future) | Spike, dropout |
| **Ignore for now** (temporarily excluding) | Removes the sensor's data for a while | Stuck for a long time |

- **No 5th "Correct" action** for drift, because in real use we can't know the true offset.
- **Safety rules** (verification):
  1. **Never ignore a sensor showing a real jam.**
  2. Don't estimate from neighbours that are themselves broken.
  3. Estimated speeds must be realistic (e.g. 0–85 mph).
  4. Don't ignore too many sensors in one area.
- Recovery is scored against the original clean data (estimate error, right-action rate, wrongly-ignored rate).
- *Brief:* §3 point 4, §8.3 stage 6, §10.

### D10. Fair race for H2 (same limit on checks)
- H2: "smart agents beat fixed programs."
- All methods use the **same tools**. Only the "choosing" differs.
- Compare under the **same limit on checks** (e.g. max 3 per sensor), and show an **accuracy vs number-of-checks** chart.
- Why it's fair: checks cost time, compute and money in real life.

### D11. Comparison methods (baselines)
| Group | Methods | Build? |
|---|---|---|
| Simple maths | Robust z-score, Hampel filter, change-point detection | ✅ |
| Classic ML | Isolation Forest, One-Class SVM, Random Forest, XGBoost | ✅ |
| LLM versions | Single agent (ReAct-style), fixed multi-agent | ✅ |
| **Our method** | Adaptive multi-agent | ✅ |
| Deep learning | LSTM-AE / USAD / TranAD | ❌ not for now |
| Traffic prediction | STGCN, DCRNN, Graph WaveNet | ❌ not for now (brief: "not direct baselines") |
| SRAF-ID | — | ❌ mention in paper only (brief: "reference") |

- *Brief:* §8.3 stages 1 and 4 (required), §9 ("should be considered").

### D12. The LLM is NOT trained, only prompted
- The LLM (Groq / Ollama) is used **as-is**: instructions + few-shot examples + tools. No fine-tuning.
- What **does** learn from the **training data** (never from test data):
  1. **Tool settings**: what's normal per sensor (e.g. how long a steady value is OK at each time of day, a sensor's usual difference from its neighbours). Simple statistics.
  2. **Confidence calculator**: a tiny maths model mapping evidence → confidence (e.g. "stuck = yes + neighbours normal → really stuck 95% of the time").
  3. **Classic ML baselines** (Random Forest, XGBoost, etc.).
  4. **Few-shot examples** for the prompt.
- Split by time: **Training 70% / Check (validation) 10% / Test 20%**. The test part is used **only for the final score**.

### D13. Real (non-faked) traffic changes in the data
- The original data contains real jams (e.g. accidents) that are not in the answer log.
- Where **nothing was faked**, the answer log only says **"no broken sensor"**: both **C0 Normal** and **C5 Traffic jam** count as correct, and the correct action is **Keep**.
- Reason: we can't verify real jams, but we can be sure the sensor wasn't broken by us. Avoids marking a correct "jam" answer as wrong.

### D14. When is the agent's answer accepted? (20 Dec 2026, tuned on validation only)
- The LLM's answer is accepted only if the **evidence model's top choice is the same label** with probability **≥ 0.75** (before: ≥ 0.86).
- If they **disagree**, the agent is pushed up to 2 times to collect more evidence; if they still disagree → **"I don't know"**. The agent never copies the model's label against the LLM.
- Reason: on 30 validation cases the 0.86 bar discarded correct answers (e.g. dropouts at 0.76). 0.75 is the same cut-off chosen on validation for XGBoost. Copying the model on disagreement was rejected: it would make the agent a copy of XGBoost and was chosen from too few cases.
- Same rule for every LLM variant (fair comparison).
- Also fixed: the spike (C1) worked example contradicted the spike rule (`back_to_normal_now` false); it now shows a spike that is back to normal.

### D15. Benchmark fix + data-based prompt rules (20 Dec 2026)
- **Bug:** an upward drift on a free-flowing sensor was cut off by the 70 mph cap and became "70.0 repeated" — identical to a stuck sensor. 10% of drifts were mostly erased, 27% weakened. **Fix:** such drifts now go downward. All 3 seeds, the confidence model, the baselines and recovery results were rebuilt; earlier LLM runs are archived in `outputs/runs/v1_drift_bug/` and are not comparable.
- **Prompt rules now use numbers measured on the training split** (e.g. spike jump ≥ 20 mph; stuck = same value ≥ 4×; jam = ≥ 25% of trusted neighbours slow and ≥ 6 of 12 readings far off). "Back to normal" was removed as a spike test: it does not separate spikes from normal blips.
- **Worked examples:** one *typical* training case per class (closest to its class median, not random), plus two **look-alikes** (a small blip that is normal; a brief dip with few slow neighbours that is normal). Training split only.
- **Target before freezing the prompts:** LLM label accuracy ≥ 85% on validation (≈ XGBoost), false claims = 0.

### D16. Original spike-like glitches are excluded (20 Dec 2026; answers the open "spike question": option A)
- No-fault alerts whose original data already shows a spike-like glitch (jump ≥ 20 mph lasting 1–2 readings) are relabelled `EXCLUDED_SPIKE` and left out of training and scoring (~900 per seed, ~8% of sampled no-fault alerts). Reason: as with D6, their true status cannot be verified; labelling them "no fault" taught the evidence model that spikes are normal (val spike recall 56% → 95% after the change).
- Prompts are **frozen** (version p4). The evidence models of seeds 0–2 were retrained.
- ⚠️ **Open:** the non-LLM baselines in `outputs/baselines/` were trained **before** D16. Before the final comparison they must be rerun on the same data (`python scripts/run_baselines.py --seeds 0 1 2`), otherwise the comparison is not like-for-like.

---

## 3. Hypotheses and how we test them

| Hypothesis | Test |
|---|---|
| **H1:** history + neighbours together beat either alone | Run simple maths + classic ML with: own history only / neighbours only / both. **No LLM needed.** |
| **H2:** smart agents beat fixed programs | Fair race with the same limit on checks (D10) |
| **H3:** evidence checks + "I don't know" reduce bad decisions | Compare with vs without the verifier and "I don't know" |

---

## 4. Setup

| Item | Decision |
|---|---|
| Deadline | ASAP (very tight) |
| Main LLM | **Groq, free tier** (no GPU needed); LLM tests use a smaller test set because of limits |
| Second LLM | **Ollama on a friend's RTX 3050**: a small model (~7–8B), **one final run** at the end |
| Non-LLM methods | Run on all test cases on a normal laptop |
| Datasets | **METR-LA first**; PEMS-BAY only if time allows |

---

## 5. Build plan

| Step | What | Proves |
|---|---|---|
| 1 | Download METR-LA, find the clean parts | — |
| 2 | Fault faker + answer sheet | — |
| 3 | Tools (checks) | — |
| 4 | Simple maths + classic ML (history / neighbours / both) | **H1** |
| 5 | AI agent on Groq: diagnosis → verifier → recovery | — |
| 6 | 2 LLM versions + fair race | **H2, H3** |
| 7 | Friend's single Ollama run | Second model |
| 8 | Hand-check ~50 real cases + write-up | Brief §11.6 |

---

## 6. Things to tell the guide / mention in the paper
- Noise skipped (no matching label in §8.2).
- "I don't know" graded as abstention, not as a class.
- Fake jams are simulated, not real verified incidents.
- Deep learning, traffic-prediction models and SRAF-ID left out for now (the brief calls them optional or reference only).
