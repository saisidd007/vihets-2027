# Recovery evaluation

Seeds: 0, 1, 2. Test split. Oracle = true diagnosis + preferred action from the D9 table, passed through the safety rules (no LLM). MAE in mph, on the corrupted readings only, against the original clean data.

| label | n | safety accepts | estimator MAE | normal-profile fill MAE | last-good hold MAE | MAE if accepted | MAE if rejected |
|---|---|---|---|---|---|---|---|
| C1 | 136 | 90.0% | 2.57 | 2.78 | 3.01 | 1.78 | 10.17 |
| C2 | 170 | 80.3% | 3.80 | 4.45 | 6.11 | 2.03 | 12.21 |
| C3 | 246 | 77.7% | 4.25 | 4.85 | 8.40 | 2.89 | 8.74 |
| C4 | 158 | 81.6% | 3.95 | 4.47 | 3.97 | 2.32 | 10.95 |
| C5 | 410 | 100.0% | nan | nan | nan | nan | nan |

## Agent runs

```
[
 {
  "n": 29,
  "action_accuracy": 0.759,
  "action_accuracy_consistent": 1.0,
  "action_accuracy_answered_only": 1.0,
  "n_answered": 21,
  "action_accuracy_by_label": {
   "C1": 0.0,
   "C2": 1.0,
   "C3": 1.0,
   "C4": 0.6,
   "C5": 1.0,
   "NOFAULT": 0.8
  },
  "unnecessary_exclusion_rate": 0.0,
  "c5_suppression_rate": 0.0,
  "n_estimates": 12,
  "recon_mae_corrupted": 2.281,
  "recon_rmse_corrupted": 3.169,
  "recon_mae_window": 2.399,
  "rule_triggers": {
   "rule 1": 0,
   "rule 2": 2,
   "rule 3": 0,
   "rule 4": 0,
   "other": 0
  },
  "file": "val_adaptive_direct_b4_s0_n5_p4.jsonl"
 }
]
```