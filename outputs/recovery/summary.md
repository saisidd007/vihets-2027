# Recovery evaluation

Seeds: 0, 1, 2. Test split. Oracle = true diagnosis + preferred action from the D9 table, passed through the safety rules (no LLM). MAE in mph, on the corrupted readings only, against the original clean data.

| label | n | safety accepts | estimator MAE | normal-profile fill MAE | last-good hold MAE | MAE if accepted | MAE if rejected |
|---|---|---|---|---|---|---|---|
| C1 | 136 | 90.0% | 2.57 | 2.79 | 3.05 | 1.77 | 10.22 |
| C2 | 170 | 80.4% | 3.81 | 4.45 | 6.10 | 2.03 | 12.31 |
| C3 | 273 | 77.0% | 4.22 | 4.85 | 8.07 | 2.89 | 8.51 |
| C4 | 158 | 81.2% | 3.95 | 4.47 | 3.97 | 2.32 | 10.86 |
| C5 | 410 | 100.0% | nan | nan | nan | nan | nan |

## Agent runs

```
[
 {
  "n": 8,
  "action_accuracy": 0.625,
  "action_accuracy_consistent": 1.0,
  "action_accuracy_answered_only": 1.0,
  "n_answered": 5,
  "action_accuracy_by_label": {
   "C1": 0.0,
   "C2": 1.0,
   "C3": 1.0,
   "C4": 0.5,
   "C5": 1.0
  },
  "unnecessary_exclusion_rate": 0.0,
  "c5_suppression_rate": 0.0,
  "n_estimates": 4,
  "recon_mae_corrupted": 2.122,
  "recon_rmse_corrupted": 2.518,
  "recon_mae_window": 2.122,
  "rule_triggers": {
   "rule 1": 0,
   "rule 2": 0,
   "rule 3": 0,
   "rule 4": 0,
   "other": 0
  },
  "file": "val_adaptive_direct_b4_s0_n5_p2.jsonl"
 }
]
```