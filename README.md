# AI Intrusion Detection System

Machine-learning intrusion detection on **CIC-IDS2017** (Kaggle: `chethuhn/network-intrusion-dataset`).

## Layout
```
Dataset/           the downloaded Parquet files (not in git)
data/processed/    cleaned data, fixed split, replay sample (not in git)
src/ids/           library: config, data, split, models, evaluate, explain,
                   anomaly, features (column names), engine (the detector),
                   flowmeter (packets -> flows), rules (cross-flow detection)
scripts/           runnable steps, one per stage
models/            trained models; detector.joblib is the deployable bundle (not in git)
reports/           metrics and charts per stage
api/               FastAPI service
dashboard/         Streamlit dashboard
samples/           example CICFlowMeter CSV for trying the API/dashboard
tests/             pytest tests for the engine and API
```

## Setup (Windows PowerShell)
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Kaggle key: kaggle.com → Settings → API → **Create New Token**, then save the downloaded
`kaggle.json` to `C:\Users\<you>\.kaggle\kaggle.json`.

## Run
```powershell
python scripts/download_data.py   # ~230 MB zip -> data/raw
python scripts/prepare_data.py    # -> data/processed/cicids2017_clean.parquet + reports/
python scripts/train_baselines.py # Stage 2 -> reports/stage2/, models/  (~5 min; --sample 0.05 for a quick test)
python scripts/audit_features.py  # Stage 3a (~25 min)
python scripts/unseen_attacks.py  # Stage 3b (~10 min; add --fpr 0.01 for the 1% budget)
python scripts/build_detector.py  # Stage 4: models/detector.joblib + replay sample (~2 min)
pytest -q                         # 29 tests, ~10 s
```

## Use the detector
Dashboard (replay demo, CSV upload, alert explanations):
```powershell
streamlit run dashboard/app.py
```
Then open http://localhost:8501.

API (interactive docs at http://127.0.0.1:8000/docs):
```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8000
```
Score a CICFlowMeter CSV:
```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict/csv?alerts_only=true" -F "file=@samples/example_cicflowmeter_java.csv"
```
The API has no authentication. Keep it on 127.0.0.1, or put it behind an authenticating
reverse proxy before exposing it on a network.

## What the cleaning does
- strips spaces from column names, fixes broken web-attack labels
- drops rows with inf/NaN, clips negative values, drops the duplicate `Fwd Header Length.1`
  column and constant columns
- removes duplicate flows
- adds `Family` (attack family), `IsAttack` (0/1) and `Day` (for time-based splits)

## Stage 2 results (test set, 329,850 flows)
Split: 70/15/15, stratified by label and capture day, fixed in `data/processed/splits.parquet`.
"False alarms/day" = false-positive rate x 372,504 benign flows per capture day.

**Attack vs benign** (threshold set on validation for <= 0.1% false alarms)

| Model | Attacks caught | Missed (of 50,472) | Precision | False alarms/day | PR-AUC |
|---|---|---|---|---|---|
| majority | 0% | 50,472 | - | 0 | - |
| logreg | 75.6% | 12,319 | 99.2% | 396 | 0.979 |
| random forest | 99.75% | 127 | 99.4% | 384 | 0.9999 |
| **LightGBM** | **99.96%** | **22** | 99.5% | 359 | 0.9998 |

**Which attack family** (8 classes)

| Model | Macro-F1 | Lowest class recall | False alarms/day |
|---|---|---|---|
| majority | 0.115 | 0.00 | 0 |
| logreg | 0.733 | 0.84 | 4,688 |
| random forest | 0.934 | 0.86 | 445 |
| LightGBM | 0.931 | 0.71 | 309 |

Notes:
- Accuracy is 99.9% for both tree models, and 84.7% for "always benign". That's why it is not used.
- Random forest vs LightGBM on macro-F1 is a tie: the "Rare" class has 7 test rows, so one flow moves macro-F1 by ~0.018.
- Weak spots: **Bot** precision is 0.63 (benign flows mislabelled as Bot) and **Rare** (Infiltration + Heartbleed) is too small to judge.
- `Init Bwd Win Bytes` is the 5th most important feature: a known CIC-IDS2017 capture artefact. Checked in Stage 3.

## Stage 3 results

Run: `python scripts/audit_features.py`, `python scripts/unseen_attacks.py`, `python scripts/unseen_attacks.py --fpr 0.01`.
Outputs in `reports/stage3/`.

### 3a. Is the model taking shortcuts? (`reports/stage3/audit/`)
Three features describe the machines' TCP setup rather than traffic behaviour
(`Init Fwd Win Bytes`, `Init Bwd Win Bytes`, `Fwd Seg Size Min`). In this lab, every attack came
from the same few machines, so these features can identify "the attacker's PC" instead of "an attack".

- **SHAP:** these 3 of 69 features drive **14.6%** of attack/benign decisions, and up to **25%** for
  web attacks and 21% for DoS.
- **Removing them** (mean of 3 seeds, same 0.1% false-alarm budget):

| | All 69 features | Robust (66, no TCP setup) |
|---|---|---|
| Attacks caught | 99.96% ± 0.00 | 99.46% ± 0.01 |
| Missed (of 50,472) | 22 | 270 |
| False alarms/day | 365 | 377 |
| Family macro-F1 | 0.920 ± 0.010 | 0.892 ± 0.008 |
| Bot caught / precision | 93% / 62% | 83% / 54% |

  Hit hardest: SQL injection (100% → 56%, only 9 test flows), Bot (96% → 78%), SSH brute force (99.9% → 93%).
- **Seeds:** binary results barely move (± 0.01%), and macro-F1 moves by about ± 0.01. Differences
  between models smaller than ~0.02 macro-F1 are noise.
- **Learning curve (robust):** 1% of the training data (15k flows) already catches 97.5% of
  attacks, 5% catches 99.0%, and 100% catches 99.5%. The known-attack task is easy; more data mostly helps the rare types.

**Decision:** deploy the **robust** model. It gives up about 0.5 points of recall on this dataset, but it
can't rely on "which lab PC sent this", which wouldn't carry over to a real network.

### 3b. Attacks the model has never seen (`reports/stage3/unseen/`)
Leave one family out: train without family F, then test on all of F's flows.

| Mean detection over 7 families | 0.1% budget (~370 alarms/day) | 1% budget (~3,700/day) |
|---|---|---|
| Classifier, family *known* (reference) | 93% | 95% |
| Classifier, family *unseen* | 24% | 30% |
| Isolation Forest (benign only) | 3% | 11% |
| Autoencoder (benign only) | 4% | 20% |
| **Hybrid: classifier OR autoencoder** | **26%** | **40%** |

Per family (1% budget, hybrid): web attacks 85%, DDoS 64%, DoS 52%, PortScan 37%, Rare 38%,
**brute force 0%, Bot 0%**.

What this means:
- Flow-based ML is a **strong detector of known attack types** but **not a zero-day detector**.
  An unseen attack is only caught if it looks like a known attack (web attacks look like other
  HTTP floods) or is statistically odd (DoS volume, Heartbleed).
- Brute force and Bot traffic look like normal logins and normal HTTPS check-ins at the flow level.
  Catching them unseen needs context across many flows (e.g. "200 failed SSH logins from one IP
  in a minute"), which is a good follow-up feature idea.
- Anomaly detection only pays off at looser budgets. The autoencoder beats the Isolation Forest.

**Design for Stage 4:** robust LightGBM (attack yes/no + family) for known attacks, plus the autoencoder as
an "unknown anomaly" layer, with an adjustable alarm budget and SHAP reasons for each alert. It's meant to sit
*alongside* a signature IDS (Snort/Suricata) and a retraining loop, not to replace them.

## Stage 4: the detector as a tool

**Design** (from Stage 3): each flow goes through
1. the live-safe LightGBM attack/benign classifier (54 features, see "Live capture" below); if it fires,
   the family model names the attack;
2. otherwise the autoencoder (trained on normal traffic only); if it fires, the flow is an "Unknown anomaly";
3. otherwise the flow is benign.

Every alert carries its top 5 reasons: SHAP values for known attacks, and the most unusual
features for anomalies, each compared with the typical benign value
(e.g. `Bwd Packet Length Std = 2,990 (normal ~0, far above normal); points to attack`).

**Alarm budget** (the share of normal flows allowed to alarm, split between the two detectors), measured on the test set:

| Budget | False alarms/day | Known attacks caught |
|---|---|---|
| 0.05% | ~159 | 98.64% |
| **0.1% (default)** | ~320 | 98.98% |
| 0.2% | ~685 | 99.22% |
| 0.5% | ~1,793 | 99.46% |
| 1% | ~3,543 | 99.59% |

**Speed:** about 10,000 flows/s scoring on a laptop CPU. Explanations cost about 6 ms per alert, so only the
first 100 alerts per batch are explained up front, and the rest on demand.

**Input formats:** this dataset's column names, CICFlowMeter (Java) names, or the Python `cicflowmeter`
names. IP, port and timestamp columns are passed through to the results. Missing features are listed
by name; inf/NaN values are set to 0 and the row is flagged.

## Live capture

```
network card ──Npcap──► scapy ──► flow meter ──► ML detector ──┐
                                 (our own)      + cross-flow  ├─► console, data/live/, dashboard "Live capture"
                                                  rules ──────┘
```

### Setup (once)
1. Install **Npcap** from https://npcap.com. This needs admin rights, so do it yourself.
   During install, tick "Install Npcap in WinPcap API-compatible Mode".
2. Find your interface name:
```powershell
python scripts/live_capture.py --list
```
### Run
```powershell
python scripts/live_capture.py --iface "Wi-Fi"
```
Then open the dashboard, choose **Live capture**, and watch alerts arrive (refreshed every 3 s).
Without Npcap you can test everything on a capture file:
```powershell
python scripts/make_demo_pcap.py
```
```powershell
python scripts/live_capture.py --pcap samples/demo_traffic.pcap
```
Only capture traffic on networks you own or are allowed to monitor.

### Why our own flow meter
The model must see numbers computed the way CIC-IDS2017 computed them (CICFlowMeter-V3, Java).
The Python `cicflowmeter` package differs: times in seconds instead of microseconds, packet
lengths including headers, a buggy active/idle calculation. So `src/ids/flowmeter.py`
re-implements the V3 definitions. Each convention was checked against the training data:

| Convention | Evidence in training data |
|---|---|
| Times in microseconds | Max Flow Duration = 119,999,992 (just under the 120 s timeout) |
| Packet length = payload bytes | Fwd Packet Length Mean = Fwd total ÷ fwd packets (100% of rows) |
| Sample std/variance (n−1) | 2-packet flows: std ÷ (max−min) = 0.7071 = 1/√2 |
| Overall length stats count the first packet twice | explains Packet Length Mean and Avg Packet Size in 99.99% of rows |
| Down/Up Ratio = bwd ÷ fwd, integer division | 100% of rows |
| Subflow features = totals | 100% of rows |
| Rates are 0 when duration is 0 | all 16 zero-duration rows |
| No single-packet flows | 0 of 2.2M rows, so the flow meter drops them too |

Two groups **could not** be reproduced, because the original tool computed them with bugs:
- TCP flag features: 0/1 values with impossible combinations, e.g. 59% of TCP flows are "PSH without ACK";
- header lengths: UDP shows 20 or 32 bytes per packet, but a UDP header is 8.

So the deployed model is **live-safe**: retrained without those 12 features (`scripts/train_live_model.py`).
It costs very little on the test set:

| | Robust (66 features) | Live-safe (54) |
|---|---|---|
| Attacks caught (0.1% budget) | 99.47% | 99.22% |
| False alarms/day | 395 | 369 |
| Family macro-F1 | 0.902 | 0.901 |
| PortScan / Bot caught | 96% / 77% | 91% / 73% |

### Cross-flow rules (`src/ids/rules.py`)
On the synthetic demo capture, the ML detector rated a SYN port scan and SSH password guessing
as benign: each of those flows on its own looks like ordinary traffic. This matches Stage 3:
scans and brute force are visible only *across* flows. So simple, transparent rules run
next to the model:
- **Port scan:** one source contacts ≥ 30 different ports on a host within 60 s.
- **Host sweep:** one source contacts ≥ 30 different hosts on one port within 60 s.
- **Brute force:** ≥ 20 connections from one source to a login service (SSH, FTP, RDP, SMB, ...) within 60 s,
  or ≥ 15 within 5 minutes (slow guessing; the first lab run showed hydra against modern OpenSSH runs at ~6 connections/min).

The rules see each connection when it **starts** (`FlowMeter.pop_started`), so they fire within seconds.
The ML model must wait until a flow ends (FIN, or 120 s), because it was trained on complete flows; that
delay, not the model (< 1 ms per flow), is what limits its speed. Packets that trail a FIN-closed connection
count as a "flow" for the model (CICFlowMeter's logic) but not as a new connection for the rules.

Each rule fires once per attacker and target, then waits 5 minutes (`--scan-ports` and `--bruteforce-conns` adjust the thresholds).
Demo capture result: 620 flows → 0 ML false alarms, and 1 port-scan plus 1 brute-force rule alert.

### Calibrate on your own network
Your traffic isn't the 2017 lab's. Capture a few hours of normal use, then:
```powershell
python scripts/calibrate_live.py
```
```powershell
python scripts/live_capture.py --iface "Wi-Fi" --model models/detector_local.joblib
```
Calibration only ever raises thresholds, so each budget's false-alarm rate holds on your traffic.
Only calibrate on traffic you trust: calibrating on an attack would teach the detector to ignore it.

### Verification
Step-by-step lab tests (real nmap, hydra, slowloris and nikto attacks between your own VMs, scored automatically by `scripts/score_lab.py`) are in [VERIFICATION.md](VERIFICATION.md).

### Your own lab data
Collect labelled attacks and normal traffic in the lab (`lab/collect.sh`), label them
(`scripts/label_lab.py`) and retrain with them (`scripts/train_with_lab.py`), always scoring
on a separate test run with different tools: see [COLLECT_DATA.md](COLLECT_DATA.md).

### Honest limits
- The synthetic demo checks the plumbing, not accuracy. Real accuracy on your network is unknown
  until you test with known attacks (e.g. an nmap scan of your own machine).
- Flows are scored when they end (FIN, or 120 s), so long connections are reported late.
- Encrypted or unusual home traffic (games, streaming, VPNs) may look anomalous. That's why calibration exists.

## Roadmap
1. ~~Setup and data cleaning~~
2. ~~Baselines: LightGBM/random forest, macro-F1, per-class recall, false alarms per day~~
3. ~~Shortcut audit (SHAP, ablation, seeds, learning curve); unseen attacks (leave-one-family-out, anomaly detectors, hybrid)~~
4. ~~Detection engine, API, dashboard, own flow meter, live capture, cross-flow rules, calibration, tests~~ · next: Docker
5. Cross-dataset test on CSE-CIC-IDS2018 / UNSW-NB15
