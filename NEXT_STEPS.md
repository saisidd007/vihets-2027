# Next steps (saved 20 Dec 2026, night)

## Where we are
- Whole pipeline built: monitor → Check 1 (LLM adjudicator, LangGraph) → Check 2 (claim check + evidence-confidence gate, no LLM) → recovery + safety rules → chat page (`streamlit run app/dashboard.py` → "Ask").
- Prompts **frozen** (version p4). Validation (30 cases): LLM label right 90%, 0 false claims; with the spike fix (D16): 22 correct / 2 wrong of 24 answered, 2.8 tools per case.
- Decided: **no LLM in Check 2.**

## Plan for the morning: final test runs, reduced scope
- **60 test cases** (10 per type), not 120.
- **Ablations** (no claim check / no confidence gate) computed by **replaying** saved runs: 0 Groq calls.
- **Baselines** on the full test set (CPU only).
- Skip the robustness set and the small-model test for now.

**Choose one:**
| Option | LLM runs | Groq calls | Free keys |
|---|---|---|---|
| A. Minimum | our agent + fixed pipeline | ~540 | ~6 |
| B. Recommended | A + single agent | ~810 | ~8 |

(The friend's GPU via Ollama would make either one an overnight run with no keys.)

## Done on 20 Dec (morning, no Groq calls)
- Baselines rerun on the D16 data (seeds 0–2): `outputs/baselines/`, log `outputs/baselines_d16_run.log`.
- Parallel keys: `.env` holds GROQ_API_KEY, GROQ_API_KEY_2, GROQ_API_KEY_3 (3 keys). `run_agents.py --workers N`
  runs N keys at once; a key that hits its daily limit is swapped for the next unused one. Each record now
  stores the git commit (V8). `--dry-run` shows what is left.
- Test sample fixed: `outputs/runs/sample_test_s0_n10.csv` (60 cases, 10 per class).
- `scripts/check_hypotheses.py`: PASS/FAIL table for every test in EVALUATION_TESTS.md, incl. ablations by
  replay; writes `outputs/hypotheses/...`. Tested end to end with a fake LLM; 29 unit tests pass.
- EVALUATION_TESTS.md section 7: reduced scope logged (before any test run).

## To do (in order)
1. Pick A or B.
2. **Commit** (V8 needs a clean, committed src/ and scripts/ before final runs).
3. Final runs (resume-safe; re-run the same command to continue):
   `python scripts/run_agents.py --variant adaptive_direct --split test --per-class 10 --workers 3`
   `python scripts/run_agents.py --variant fixed --split test --per-class 10 --workers 3`
   (B also: `--variant single`)
4. `python scripts/check_hypotheses.py --split test --per-class 10` → results.md → paper tables.
5. Push to github.com/saisidd007/vihets-2027; write the paper.

## Done 20 Dec (afternoon): PEMS-BAY replication
- Full pipeline on PEMS-BAY (`FORENSICS_DATASET=pems-bay`): benchmark + features + evidence model (3 seeds), baselines, recovery oracle, agent + fixed LLM runs (60 cases), check_hypotheses.
- PDF: `outputs/pems-bay/report/VEHITS_pemsbay_replication.pdf` (`python scripts/make_pemsbay_report.py`). Main report updated to point to it.
