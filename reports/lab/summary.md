# Lab verification results

Victim 192.168.56.10; 9,619 flows/alerts involving it.

| test | expected | outcome | flows | flows alerted | share alerted | alerts by | families | detected after (s) |
|---|---|---|---|---|---|---|---|---|
| normal | Benign | PASS (no alerts) | 120 | 0 | 0.0% | - | - | - |
| port_scan | PortScan | DETECTED | 1002 | 0 | 0.0% | rule 1 | PortScan 1 | 18 |
| service_scan | PortScan | DETECTED (other family) | 114 | 1 | 0.9% | attack 1 | DoS 1 | 11 |
| ssh_brute | BruteForce | DETECTED | 30 | 5 | 16.7% | attack 5, rule 1 | BruteForce 3, PortScan 3 | 48 |
| slowloris | DoS | DETECTED | 1018 | 34 | 3.3% | anomaly 17, attack 17 | Unknown 17, DoS 17 | 46 |
| http_flood | DoS | DETECTED | 7058 | 611 | 8.7% | anomaly 483, attack 128, rule 2 | Unknown 483, DoS 128, BruteForce 1, PortScan 1 | 1 |
| web_scan | WebAttack | MISSED | 273 | 0 | 0.0% | - | - | - |

Outside the test windows: 0 flows, 0 alerts (false alarms).

Detected = at least one alert during the test. 'Detected after' = seconds from the test's start until the first alert was raised. 'Share alerted' is the per-flow view: rules raise one alert per attack, the ML model one per flow.