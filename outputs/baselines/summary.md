# Non-LLM baselines (test split)

Seeds: [0, 1, 2]. Mean ± 95% CI across seeds (t-interval). Per-seed bootstrap CIs are in results_seed*.csv.
Scoring: NOFAULT cases count as correct for C0 or C5 (D13). Coverage / selective accuracy use a threshold chosen on val for 95% selective accuracy.

## Diagnosis

| method | group | accuracy | macro-F1 | Brier | ECE | coverage | selective acc |
|---|---|---|---|---|---|---|---|
| rule_cascade_only | statistical | 0.787 ± 0.025 | 0.592 ± 0.007 |  |  |  |  |
| robust_z+rules | statistical | 0.723 ± 0.002 | 0.187 ± 0.132 |  |  |  |  |
| hampel_filter+rules | statistical | 0.738 ± 0.113 | 0.388 ± 0.441 |  |  |  |  |
| cusum_changepoint+rules | statistical | 0.723 ± 0.005 | 0.171 ± 0.016 |  |  |  |  |
| isolation_forest+rules | classic_ml | 0.776 ± 0.008 | 0.538 ± 0.047 |  |  |  |  |
| one_class_svm+rules | classic_ml | 0.781 ± 0.002 | 0.504 ± 0.036 |  |  |  |  |
| random_forest[temporal] | H1_temporal | 0.921 ± 0.009 | 0.857 ± 0.018 | 0.120 ± 0.013 | 0.101 ± 0.007 | 0.848 ± 0.026 | 0.953 ± 0.011 |
| random_forest[spatial] | H1_spatial | 0.848 ± 0.012 | 0.658 ± 0.015 | 0.240 ± 0.010 | 0.139 ± 0.015 | 0.243 ± 0.254 | 0.943 ± 0.025 |
| random_forest[combined] | classic_ml | 0.926 ± 0.009 | 0.864 ± 0.017 | 0.113 ± 0.013 | 0.097 ± 0.010 | 0.894 ± 0.065 | 0.953 ± 0.004 |
| xgboost[temporal] | H1_temporal | 0.921 ± 0.012 | 0.861 ± 0.015 | 0.122 ± 0.019 | 0.032 ± 0.026 | 0.844 ± 0.056 | 0.953 ± 0.013 |
| xgboost[spatial] | H1_spatial | 0.826 ± 0.013 | 0.658 ± 0.026 | 0.265 ± 0.017 | 0.051 ± 0.007 | 0.126 ± 0.144 | 0.954 ± 0.047 |
| xgboost[combined] | classic_ml | 0.930 ± 0.015 | 0.877 ± 0.028 | 0.110 ± 0.018 | 0.027 ± 0.005 | 0.910 ± 0.046 | 0.951 ± 0.009 |

## Detection (sensor fault C1-C4 vs not)

| detector          |   auroc |   recall_sensor_faults |   false_alarm_rate |   balanced_accuracy |
|:------------------|--------:|-----------------------:|-------------------:|--------------------:|
| cusum_changepoint |  0.4024 |                 0.0064 |             0.0144 |              0.496  |
| hampel_filter     |  0.4394 |                 0.4099 |             0.4147 |              0.4976 |
| isolation_forest  |  0.8255 |                 0.6587 |             0.1602 |              0.7492 |
| one_class_svm     |  0.8582 |                 0.6324 |             0.0855 |              0.7735 |
| robust_z          |  0.3107 |                 0.0228 |             0.0291 |              0.4969 |

## Fixed pipeline: accuracy vs number of tools (H2 reference)

|                                                                               |   fixed_rules_accuracy |   fixed_rules_macro_f1 |   fixed_xgb_accuracy |   fixed_xgb_macro_f1 |   fixed_xgb_coverage |   fixed_xgb_selective_accuracy |
|:------------------------------------------------------------------------------|-----------------------:|-----------------------:|---------------------:|---------------------:|---------------------:|-------------------------------:|
| (1, 'deviation')                                                              |                 0.6817 |                 0.1801 |               0.8756 |               0.755  |               0.3584 |                         0.9649 |
| (2, 'deviation+neighbour_consensus')                                          |                 0.7992 |                 0.3615 |               0.9    |               0.793  |               0.6782 |                         0.9565 |
| (3, 'deviation+neighbour_consensus+flatline')                                 |                 0.8301 |                 0.4854 |               0.9198 |               0.8522 |               0.8264 |                         0.9552 |
| (4, 'deviation+neighbour_consensus+flatline+missing')                         |                 0.8396 |                 0.6061 |               0.9228 |               0.8596 |               0.8721 |                         0.9502 |
| (5, 'deviation+neighbour_consensus+flatline+missing+spike')                   |                 0.6367 |                 0.5938 |               0.9245 |               0.8657 |               0.8707 |                         0.9527 |
| (6, 'deviation+neighbour_consensus+flatline+missing+spike+propagation')       |                 0.7862 |                 0.5926 |               0.9272 |               0.8698 |               0.8928 |                         0.9529 |
| (7, 'deviation+neighbour_consensus+flatline+missing+spike+propagation+drift') |                 0.7868 |                 0.5924 |               0.9305 |               0.877  |               0.9103 |                         0.9511 |