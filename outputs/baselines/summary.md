# Non-LLM baselines (test split)

Seeds: [0, 1, 2]. Mean ± 95% CI across seeds (t-interval). Per-seed bootstrap CIs are in results_seed*.csv.
Scoring: NOFAULT cases count as correct for C0 or C5 (D13). Coverage / selective accuracy use a threshold chosen on val for 95% selective accuracy.

## Diagnosis

| method | group | accuracy | macro-F1 | Brier | ECE | coverage | selective acc |
|---|---|---|---|---|---|---|---|
| rule_cascade_only | statistical | 0.805 ± 0.007 | 0.642 ± 0.029 |  |  |  |  |
| robust_z+rules | statistical | 0.725 ± 0.013 | 0.294 ± 0.040 |  |  |  |  |
| hampel_filter+rules | statistical | 0.708 ± 0.009 | 0.278 ± 0.044 |  |  |  |  |
| cusum_changepoint+rules | statistical | 0.709 ± 0.013 | 0.172 ± 0.016 |  |  |  |  |
| isolation_forest+rules | classic_ml | 0.788 ± 0.022 | 0.652 ± 0.013 |  |  |  |  |
| one_class_svm+rules | classic_ml | 0.777 ± 0.022 | 0.639 ± 0.021 |  |  |  |  |
| random_forest[temporal] | H1_temporal | 0.931 ± 0.012 | 0.897 ± 0.018 | 0.103 ± 0.016 | 0.105 ± 0.006 | 0.931 ± 0.062 | 0.952 ± 0.015 |
| random_forest[spatial] | H1_spatial | 0.842 ± 0.003 | 0.668 ± 0.017 | 0.249 ± 0.008 | 0.138 ± 0.007 | 0.104 ± 0.107 | 0.942 ± 0.030 |
| random_forest[combined] | classic_ml | 0.939 ± 0.013 | 0.911 ± 0.025 | 0.095 ± 0.012 | 0.101 ± 0.011 | 0.966 ± 0.054 | 0.950 ± 0.005 |
| xgboost[temporal] | H1_temporal | 0.936 ± 0.018 | 0.905 ± 0.027 | 0.101 ± 0.017 | 0.030 ± 0.007 | 0.926 ± 0.036 | 0.953 ± 0.007 |
| xgboost[spatial] | H1_spatial | 0.821 ± 0.006 | 0.669 ± 0.013 | 0.276 ± 0.003 | 0.061 ± 0.007 | 0.080 ± 0.028 | 0.957 ± 0.058 |
| xgboost[combined] | classic_ml | 0.946 ± 0.012 | 0.921 ± 0.019 | 0.086 ± 0.023 | 0.026 ± 0.007 | 0.975 ± 0.058 | 0.953 ± 0.004 |

## Detection (sensor fault C1-C4 vs not)

| detector          |   auroc |   recall_sensor_faults |   false_alarm_rate |   balanced_accuracy |
|:------------------|--------:|-----------------------:|-------------------:|--------------------:|
| cusum_changepoint |  0.4209 |                 0.0071 |             0.0165 |              0.4952 |
| hampel_filter     |  0.4733 |                 0.1189 |             0.0872 |              0.5158 |
| isolation_forest  |  0.8054 |                 0.7576 |             0.3176 |              0.72   |
| one_class_svm     |  0.8496 |                 0.7628 |             0.2458 |              0.7585 |
| robust_z          |  0.3654 |                 0.1034 |             0.0994 |              0.502  |

## Fixed pipeline: accuracy vs number of tools (H2 reference)

|                                                                               |   fixed_rules_accuracy |   fixed_rules_macro_f1 |   fixed_xgb_accuracy |   fixed_xgb_macro_f1 |   fixed_xgb_coverage |   fixed_xgb_selective_accuracy |
|:------------------------------------------------------------------------------|-----------------------:|-----------------------:|---------------------:|---------------------:|---------------------:|-------------------------------:|
| (1, 'deviation')                                                              |                 0.6707 |                 0.1865 |               0.8815 |               0.7886 |               0.5629 |                         0.9548 |
| (2, 'deviation+neighbour_consensus')                                          |                 0.8093 |                 0.3786 |               0.9092 |               0.8278 |               0.7214 |                         0.9577 |
| (3, 'deviation+neighbour_consensus+flatline')                                 |                 0.848  |                 0.5407 |               0.9298 |               0.8868 |               0.8913 |                         0.9522 |
| (4, 'deviation+neighbour_consensus+flatline+missing')                         |                 0.8615 |                 0.6667 |               0.9318 |               0.8914 |               0.9059 |                         0.9528 |
| (5, 'deviation+neighbour_consensus+flatline+missing+spike')                   |                 0.6871 |                 0.6595 |               0.9431 |               0.9153 |               0.9711 |                         0.949  |
| (6, 'deviation+neighbour_consensus+flatline+missing+spike+propagation')       |                 0.8055 |                 0.644  |               0.9427 |               0.9141 |               0.9665 |                         0.952  |
| (7, 'deviation+neighbour_consensus+flatline+missing+spike+propagation+drift') |                 0.8054 |                 0.6424 |               0.9463 |               0.9208 |               0.975  |                         0.9525 |