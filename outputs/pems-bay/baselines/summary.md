# Non-LLM baselines (test split)

Seeds: [0, 1, 2]. Mean ± 95% CI across seeds (t-interval). Per-seed bootstrap CIs are in results_seed*.csv.
Scoring: NOFAULT cases count as correct for C0 or C5 (D13). Coverage / selective accuracy use a threshold chosen on val for 95% selective accuracy.

## Diagnosis

| method | group | accuracy | macro-F1 | Brier | ECE | coverage | selective acc |
|---|---|---|---|---|---|---|---|
| rule_cascade_only | statistical | 0.859 ± 0.025 | 0.756 ± 0.020 |  |  |  |  |
| robust_z+rules | statistical | 0.791 ± 0.025 | 0.372 ± 0.031 |  |  |  |  |
| hampel_filter+rules | statistical | 0.743 ± 0.016 | 0.338 ± 0.034 |  |  |  |  |
| cusum_changepoint+rules | statistical | 0.855 ± 0.024 | 0.744 ± 0.021 |  |  |  |  |
| isolation_forest+rules | classic_ml | 0.814 ± 0.047 | 0.695 ± 0.085 |  |  |  |  |
| one_class_svm+rules | classic_ml | 0.833 ± 0.018 | 0.652 ± 0.074 |  |  |  |  |
| random_forest[temporal] | H1_temporal | 0.950 ± 0.020 | 0.925 ± 0.017 | 0.076 ± 0.011 | 0.092 ± 0.003 | 1.000 ± 0.002 | 0.950 ± 0.019 |
| random_forest[spatial] | H1_spatial | 0.827 ± 0.016 | 0.688 ± 0.009 | 0.250 ± 0.009 | 0.078 ± 0.020 | 0.132 ± 0.100 | 0.972 ± 0.044 |
| random_forest[combined] | classic_ml | 0.952 ± 0.007 | 0.925 ± 0.003 | 0.076 ± 0.011 | 0.079 ± 0.004 | 1.000 | 0.952 ± 0.007 |
| xgboost[temporal] | H1_temporal | 0.956 ± 0.010 | 0.934 ± 0.005 | 0.069 ± 0.011 | 0.021 ± 0.005 | 1.000 | 0.956 ± 0.010 |
| xgboost[spatial] | H1_spatial | 0.798 ± 0.019 | 0.679 ± 0.009 | 0.296 ± 0.009 | 0.065 ± 0.016 | 0.189 ± 0.207 | 0.961 ± 0.061 |
| xgboost[combined] | classic_ml | 0.959 ± 0.006 | 0.935 ± 0.007 | 0.066 ± 0.012 | 0.017 ± 0.008 | 1.000 | 0.959 ± 0.006 |

## Detection (sensor fault C1-C4 vs not)

| detector          |   auroc |   recall_sensor_faults |   false_alarm_rate |   balanced_accuracy |
|:------------------|--------:|-----------------------:|-------------------:|--------------------:|
| cusum_changepoint |  0.3726 |                 0.9566 |             0.9162 |              0.5202 |
| hampel_filter     |  0.5607 |                 0.2322 |             0.1184 |              0.5569 |
| isolation_forest  |  0.7478 |                 0.7363 |             0.3711 |              0.6826 |
| one_class_svm     |  0.8537 |                 0.6831 |             0.064  |              0.8095 |
| robust_z          |  0.4048 |                 0.1562 |             0.1148 |              0.5207 |

## Fixed pipeline: accuracy vs number of tools (H2 reference)

|                                                                               |   fixed_rules_accuracy |   fixed_rules_macro_f1 |   fixed_xgb_accuracy |   fixed_xgb_macro_f1 |   fixed_xgb_coverage |   fixed_xgb_selective_accuracy |
|:------------------------------------------------------------------------------|-----------------------:|-----------------------:|---------------------:|---------------------:|---------------------:|-------------------------------:|
| (1, 'deviation')                                                              |                 0.5931 |                 0.1676 |               0.8385 |               0.7512 |               0.5209 |                         0.944  |
| (2, 'deviation+neighbour_consensus')                                          |                 0.7543 |                 0.3494 |               0.8618 |               0.7704 |               0.6051 |                         0.9474 |
| (3, 'deviation+neighbour_consensus+flatline')                                 |                 0.78   |                 0.4899 |               0.944  |               0.9104 |               0.9808 |                         0.9486 |
| (4, 'deviation+neighbour_consensus+flatline+missing')                         |                 0.8183 |                 0.6618 |               0.9439 |               0.9101 |               0.9738 |                         0.9508 |
| (5, 'deviation+neighbour_consensus+flatline+missing+spike')                   |                 0.8057 |                 0.7489 |               0.9499 |               0.9236 |               0.9941 |                         0.9513 |
| (6, 'deviation+neighbour_consensus+flatline+missing+spike+propagation')       |                 0.8366 |                 0.7409 |               0.9524 |               0.9267 |               0.9951 |                         0.9533 |
| (7, 'deviation+neighbour_consensus+flatline+missing+spike+propagation+drift') |                 0.8594 |                 0.7557 |               0.9588 |               0.9354 |               1      |                         0.9588 |