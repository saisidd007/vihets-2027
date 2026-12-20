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

## To do (in order)
1. Pick A or B; get keys (or the friend's GPU).
2. Add parallel-key support (3–4 keys at once → ~2–3 h instead of a day).
3. Rerun baselines on the D16 data: `python scripts/run_baselines.py --seeds 0 1 2` (~40 min, no Groq). **Needed for a fair comparison.**
4. Final runs on `--split test --per-class 10`.
5. PASS/FAIL script → paper tables and plots (`EVALUATION_TESTS.md`).
6. Git: everything is staged but **not committed**; remote `origin` = github.com/saisidd007/vihets-2027.
7. Write the paper.
