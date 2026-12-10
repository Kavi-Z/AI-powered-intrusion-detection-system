# Lab verification results

Victim 192.168.56.10; 1,273 flows/alerts involving it.

| test | expected | outcome | flows | flows alerted | share alerted | alerts by | families | first alert after (s) |
|---|---|---|---|---|---|---|---|---|
| normal | Benign | PASS (no alerts) | 120 | 0 | 0.0% | - | - | - |
| port_scan | PortScan | DETECTED | 1002 | 0 | 0.0% | rule 1 | PortScan 1 | 0.9 |
| service_scan | PortScan | DETECTED (other family) | 116 | 1 | 0.9% | attack 1 | DoS 1 | 2.2 |
| ssh_brute | BruteForce | MISSED | 34 | 0 | 0.0% | - | - | - |
| slowloris | DoS | MISSED | 0 | 0 | - | - | - | - |
| http_flood | DoS | MISSED | 0 | 0 | - | - | - | - |
| web_scan | WebAttack | MISSED | 0 | 0 | - | - | - | - |

Outside the test windows: 0 flows, 0 alerts (false alarms).

Detected = at least one alert during the test. 'Share alerted' is the per-flow view: rules raise one alert per attack, the ML model one per flow.