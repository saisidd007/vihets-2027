# Agentic Traffic Sensor Forensics

Code, results and reproduction steps for **VEHITS 2027: Agentic Traffic Sensor Forensics**.

When a traffic sensor's reading looks wrong, there are two possible causes:

- the **sensor is faulty** (a spike, a stuck value, drift or dropout), or
- **traffic really changed** (a jam or an incident).

This project builds an LLM-based multi-agent system that investigates each alert. It:

1. chooses which evidence to collect, from the sensor's own history and from its road-network neighbours;
2. proposes a diagnosis;
3. has every factual claim checked against the data;
4. gives an answer only when an independent evidence model agrees (otherwise it says "I don't know");
5. recommends a safe recovery action, which fixed safety rules can overrule.

It is evaluated on two public traffic datasets, **METR-LA** and **PEMS-BAY**, using a controlled benchmark of injected faults. Pass criteria were pre-registered before any test run.

---

## Contents

| Path | What it is |
|---|---|
| `src/forensics/` | The method: data loading, fault injection, evidence tools, agents (LangGraph), claim verifier, confidence gate, recovery and safety rules, baselines, evaluation |
| `scripts/` | Command-line steps to build the benchmark, train, run the agents, evaluate and build the reports |
| `tests/` | Unit tests (`pytest`) |
| `app/` | Optional local Streamlit dashboard to ask the agent about a sensor and browse runs |
| `EVALUATION_TESTS.md` | **Pre-registered tests and pass criteria**, fixed on 19 Dec 2026 before any test-split run |
| `DECISIONS.md` | Design decisions (referred to as D1, D2, ... in the reports) |
| `outputs/` | METR-LA results: baselines, agent runs, tests, recovery |
| `outputs/pems-bay/` | PEMS-BAY results, same layout |
| `outputs/json-results/` | All results for both datasets as JSON (see `info.txt` there) |
| `outputs/report/` | PDF reports with all results and figures |

## Method in brief

| Step | Component |
|---|---|
| Alert | A monitor flags a sensor whose speed is far from normal |
| Investigate | An LLM **adjudicator** asks a **temporal agent** (the sensor's own history) and a **spatial agent** (its neighbours) for evidence. It chooses the tools adaptively, within a budget of 4 |
| Verify | Every factual claim the LLM makes is checked against the tool outputs; a false or missing claim means abstain |
| Gate | A separate evidence model must agree with the LLM's label with probability >= 0.75, otherwise abstain (C6) |
| Recover | A recovery agent proposes Keep, Estimate, Ignore or Flag. Fixed safety rules can overrule it (e.g. never hide a real traffic change) |

Labels: C0 normal, C1 spike, C2 stuck, C3 drift, C4 dropout, C5 real traffic change, C6 abstain.

Our agent (`adaptive_direct`) is compared with:

- a fixed LLM pipeline (same LLM and checks, tools in a fixed order);
- fixed rule pipelines on 1 to 7 tools;
- statistical detectors;
- random forest and XGBoost.

## Main results

60 balanced test cases per dataset, with the LLM `openai/gpt-oss-120b` (Groq, temperature 0) and a budget of 4 tools.

| | METR-LA | PEMS-BAY |
|---|---|---|
| Our agent: answered | 53 / 60 (88.3%) | 44 / 60 (73.3%) |
| Our agent: correct when answering | 45 / 53 (84.9%) | 42 / 44 (95.5%) |
| Our agent: macro-F1 (abstain = miss) | 0.796 | 0.778 |
| Fixed LLM pipeline: macro-F1 | 0.670 | 0.710 |
| Tools per case: our agent vs fixed pipeline | 2.82 vs 4.00 | 2.83 vs 4.00 |
| XGBoost, all 7 tools, full test split (3 seeds): macro-F1 | 0.921 | 0.935 |
| Pre-registered tests: PASS / FAIL / REPORT / NOT RUN | 14 / 9 / 9 / 8 | 13 / 10 / 10 / 7 |

The full tables, every test, the failed tests and the limitations are in `outputs/report/` and `outputs/json-results/`. Supervised XGBoost and random forest score higher macro-F1 than the LLM agents on both datasets. The reports say which claims hold on which dataset.

## Setup

Requires Python 3.12.

```bash
pip install -r requirements.txt
```

### Data

The datasets are not included. Download them from the DCRNN repository (Li et al., ICLR 2018): https://github.com/liyaguang/DCRNN. Put these files in `data/raw/`:

| Dataset | Files |
|---|---|
| METR-LA | `metr-la.h5`, `adj_mx.pkl`, `distances_la_2012.csv`, `graph_sensor_locations.csv` |
| PEMS-BAY | `pems-bay.h5`, `distances_bay_2017.csv`, `graph_sensor_locations_bay.csv` |

The `.h5` files are linked from the DCRNN README; the others are in its `data/sensor_graph/` folder.

- For PEMS-BAY the adjacency matrix is rebuilt from `distances_bay_2017.csv` with DCRNN's rule, so `adj_mx_bay.pkl` is not needed.
- `adj_mx.pkl` is a Python pickle. Only use a copy from the official source.

### LLM access

The agents call `openai/gpt-oss-120b` through the Groq API. Put your key in a `.env` file in the project root:

```
GROQ_API_KEY=your-key
```

`.env` is git-ignored. Without a key, every step except running the agents still works, including all baselines and report building from the saved runs. Responses are cached locally in `outputs/llm_cache.sqlite`, which is not part of the repository.

### Choosing the dataset

Every script reads the environment variable `FORENSICS_DATASET`:

- `metr-la` is the default; results are written to `outputs/`;
- `pems-bay` writes results to `outputs/pems-bay/`.

```bash
export FORENSICS_DATASET=pems-bay          # bash
$env:FORENSICS_DATASET = "pems-bay"        # PowerShell
```

## Reproducing the results

Run these for each dataset, with `FORENSICS_DATASET` set as above.

```bash
# 1. benchmark with injected faults, features, evidence model (no LLM)
for s in 0 1 2; do
  python scripts/build_benchmark.py --seed $s
  python scripts/build_features.py  --seed $s
  python scripts/train_confidence.py --seed $s
done

# 2. non-LLM baselines on the full test split, 3 seeds
python scripts/run_baselines.py --seeds 0 1 2

# 3. LLM runs on the 60 test cases (needs GROQ_API_KEY)
python scripts/run_agents.py --variant adaptive_direct --split test --per-class 10 --budget 4
python scripts/run_agents.py --variant fixed           --split test --per-class 10 --budget 4

# 4. recovery evaluation and the pre-registered tests
python scripts/eval_recovery.py --seeds 0 1 2
python scripts/check_hypotheses.py --split test --per-class 10

# 5. JSON results and PDF reports (after both datasets are done)
python scripts/export_json_results.py
python scripts/make_results_report.py
python scripts/make_pemsbay_report.py
python scripts/make_combined_report.py
python scripts/make_system_report.py
```

About the LLM runs:

- `run_agents.py` resumes where it stopped.
- `--workers N` runs several Groq keys in parallel (`GROQ_API_KEY_2`, `GROQ_API_KEY_3`, ... in `.env`).
- `--dry-run` shows the sample without calling the LLM.
- Each run record stores the git commit it was produced with.

The LLM runs at temperature 0, but hosted LLM outputs are not guaranteed to be bit-identical over time. The saved run files in `outputs/runs/` and `outputs/pems-bay/runs/` are the ones the reported numbers come from. Steps 4 and 5 recompute every number from them without any LLM calls.

### Tests

```bash
pytest tests
```

### Dashboard (optional)

```bash
python -m streamlit run app/dashboard.py
```

The dashboard has four pages:

- **Ask:** ask the agent about any sensor and time, and see every step;
- **Runs overview:** scores of each agent run;
- **Case explorer:** one test case in detail;
- **Fake faults:** browse the injected faults.

It uses METR-LA by default.

## Pre-registration and honesty notes

- The test criteria in `EVALUATION_TESTS.md` were fixed before any test-split run. They were not changed afterwards, and both datasets use the same criteria.
- Prompts were frozen (version p4) on the validation split. Nothing was tuned on PEMS-BAY.
- Rows named `AG-noverify`, `AG-nogate` and `AG-neither` replay the logged runs with a check switched off. They are diagnostics, not results.
- Some planned tests were not run (budgets 2 and 3, single-agent variants, a second LLM, human review). They are reported as NOT RUN.

## Citation

If you use this code, please cite the paper (reference to be added on publication) and the DCRNN datasets:

```
Y. Li, R. Yu, C. Shahabi, Y. Liu. Diffusion Convolutional Recurrent Neural Network:
Data-Driven Traffic Forecasting. ICLR 2018.
```

## License

Code: MIT, see `LICENSE.md`. The METR-LA and PEMS-BAY datasets are not part of this repository and are subject to their own terms.
