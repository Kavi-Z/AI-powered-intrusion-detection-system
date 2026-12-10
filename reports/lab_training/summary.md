# Retraining with lab data

Model `20261210-0918-lab` · training runs ['normal1', 'train1', 'train2'] · test runs ['test1'] · lab weight 20.0 · cap 3000 flows per test

## CIC-IDS2017 test set (0.1% budget)

| model | attacks caught | false alarms/day | family macro-F1 |
|---|---|---|---|
| current | 98.98% | 320 | 0.901 |
| with lab data | 96.22% | 329 | 0.695 |

## Held-out lab runs

The test runs use different tools and settings than the training runs and were never used for training, early stopping or thresholds.

| run | test | expected | flows | alerted (current) | alerted (lab model) | result (current) | result (lab model) | named right (current) | named right (lab model) |
|---|---|---|---|---|---|---|---|---|---|
| test1 | normal_1 | Benign | 102 | 0.0% | 0.0% | clean | clean | - | - |
| test1 | port_scan | PortScan | 1003 | 0.1% | 66.0% | noticed | noticed | 100% | 100% |
| test1 | service_scan | PortScan | 207 | 1.0% | 39.1% | noticed | noticed | 50% | 100% |
| test1 | ssh_brute | BruteForce | 52 | 0.0% | 0.0% | MISSED | MISSED | - | - |
| test1 | normal_2 | Benign | 114 | 0.0% | 0.0% | clean | clean | - | - |
| test1 | web_login | WebAttack | 267 | 0.0% | 0.4% | MISSED | noticed | - | - |
| test1 | web_scan | WebAttack | 84 | 0.0% | 16.7% | MISSED | noticed | - | 29% |
| test1 | slow_read | DoS | 758 | 0.3% | 24.9% | noticed | noticed | - | 85% |
| test1 | http_flood | DoS | 43648 | 0.1% | 13.1% | noticed | noticed | 69% | 4% |
| test1 | normal_3 | Benign | 116 | 0.0% | 0.0% | clean | clean | - | - |

'alerted' = share of the test's flows that raised an ML alert; 'noticed' = at least one. Cross-flow rule alerts are not included here: this compares the models only.