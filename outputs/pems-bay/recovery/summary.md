# Recovery evaluation

Seeds: 0, 1, 2. Test split. Oracle = true diagnosis + preferred action from the D9 table, passed through the safety rules (no LLM). MAE in mph, on the corrupted readings only, against the original clean data.

| label | n | safety accepts | estimator MAE | normal-profile fill MAE | last-good hold MAE | MAE if accepted | MAE if rejected |
|---|---|---|---|---|---|---|---|
| C1 | 139 | 95.2% | 1.65 | 1.87 | 1.10 | 1.48 | 5.50 |
| C2 | 169 | 86.8% | 2.64 | 3.12 | 3.62 | 1.88 | 7.16 |
| C3 | 195 | 83.6% | 2.90 | 3.66 | 8.42 | 1.96 | 7.81 |
| C4 | 153 | 85.8% | 2.12 | 2.43 | 1.75 | 1.67 | 4.78 |
| C5 | 355 | 100.0% | nan | nan | nan | nan | nan |

## Agent runs

```
[
 {
  "n": 60,
  "action_accuracy": 0.75,
  "action_accuracy_consistent": 0.767,
  "action_accuracy_answered_only": 0.795,
  "n_answered": 44,
  "action_accuracy_by_label": {
   "C1": 0.5,
   "C2": 0.8,
   "C3": 1.0,
   "C4": 0.7,
   "C5": 0.7,
   "NOFAULT": 0.8
  },
  "unnecessary_exclusion_rate": 0.0,
  "c5_suppression_rate": 0.0,
  "n_estimates": 25,
  "recon_mae_corrupted": 1.528,
  "recon_rmse_corrupted": 2.388,
  "recon_mae_window": 1.696,
  "rule_triggers": {
   "rule 1": 0,
   "rule 2": 5,
   "rule 3": 0,
   "rule 4": 0,
   "other": 0
  },
  "file": "test_adaptive_direct_b4_s0_n10.jsonl"
 },
 {
  "n": 60,
  "action_accuracy": 0.683,
  "action_accuracy_consistent": 0.733,
  "action_accuracy_answered_only": 0.773,
  "n_answered": 44,
  "action_accuracy_by_label": {
   "C1": 0.1,
   "C2": 0.8,
   "C3": 0.8,
   "C4": 0.7,
   "C5": 0.8,
   "NOFAULT": 0.9
  },
  "unnecessary_exclusion_rate": 0.0,
  "c5_suppression_rate": 0.0,
  "n_estimates": 21,
  "recon_mae_corrupted": 1.759,
  "recon_rmse_corrupted": 2.679,
  "recon_mae_window": 1.745,
  "rule_triggers": {
   "rule 1": 0,
   "rule 2": 4,
   "rule 3": 0,
   "rule 4": 0,
   "other": 0
  },
  "file": "test_fixed_b4_s0_n10.jsonl"
 }
]
```