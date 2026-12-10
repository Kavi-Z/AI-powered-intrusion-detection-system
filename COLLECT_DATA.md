# Collecting your own lab data and retraining

Goal: teach the model what attacks and normal traffic look like **on your own
network**, then prove it with a run it has never seen.

```
 run 1..3 (train profile)  ─┐
                            ├─► label_lab.py ─► train_with_lab.py ─► scores on the TEST run
 run 4    (test profile)   ─┘                     (never trained on)
```

**The honesty rule:** the test run is never used for training, and it uses different
tools and settings (nmap connect scan instead of SYN scan, medusa instead of hydra,
dirb instead of nikto, siege instead of ab, slow-read instead of slow-headers).
A good score on it means the model learned *attack behaviour*, not *these exact tools*.

Where to type each command:
- **[Windows]**: PowerShell in `C:\Users\Kza\Desktop\Projects\AI Intrusion Detection`
- **[WSL]**: the Ubuntu app
- **[VM]**: the VirtualBox Ubuntu VM (you won't need to type in it any more after step 1)

Only run this against your own lab VM.

---

## 1. Prepare the VM (once)
Start the VM. **[Windows]** Copy the setup script to the VM and run it there, over SSH.
Replace `yourname` with your VM username, the one whose password you reset:
```powershell
scp lab/victim_setup.sh yourname@192.168.56.10:
```
```powershell
ssh -t yourname@192.168.56.10 "sudo bash victim_setup.sh"
```
It asks for your VM password, twice (`ssh`, then `sudo`), then for a **new lab password**
used for the accounts `labuser` and `webuser`. Choose one and remember it.
If your lab card isn't `enp0s8`, add its name at the end: `"sudo bash victim_setup.sh enp0s3"`.

It sets the permanent lab address, starts SSH and Apache at boot, creates a website
with pages and files of many sizes, and adds a password-protected area `/secure/`.

## 2. Install the tools (once)
**[WSL]**
```bash
sudo apt update && sudo apt install -y nmap hydra slowhttptest apache2-utils nikto curl wget sshpass
```
These are for the test run. Install the ones that exist; the script falls back to other tools if any is missing:
```bash
sudo apt install -y medusa siege dirb
```

## 3. Collect runs
Each run takes about **35 minutes** (normal traffic three times, plus 8 attacks, with pauses).
Do **3 train runs, 1 normal run and 1 test run**, ideally at different times or on different days.

For every run, use a new name: `train1`, `train2`, `train3`, `normal1`, then `test1`.

Why a normal run: a person browsing makes far fewer connections than a flood, so attack runs
contain about 30 attack flows for every normal one. Too few normal examples and the model
learns "lab traffic = attack". `bash lab/collect.sh normal1 normal` is 30 minutes of normal use only.

**[Windows]** Start the detector, saving into the run's folder:
```powershell
.\.venv\Scripts\python.exe scripts/live_capture.py --iface "VirtualBox Host-Only Ethernet Adapter" --out data/lab_runs/train1 --save-pcap --quiet
```
**[WSL]** When it says `Capturing on ...`, start the traffic:
```bash
cd "/mnt/c/Users/Kza/Desktop/Projects/AI Intrusion Detection"
```
```bash
bash lab/collect.sh train1 train
```
It asks for the lab password (from step 1) and your WSL password (once, for the SYN scan).
When it prints `Run train1 finished`, wait 2 minutes, then press **Ctrl+C** in the detector window.
Check its last line: `Packets dropped by the capture driver: 0`. If that's not 0, tell me.

Repeat with `train2` and `train3`. For the test run, change both the folder and the profile:
```powershell
.\.venv\Scripts\python.exe scripts/live_capture.py --iface "VirtualBox Host-Only Ethernet Adapter" --out data/lab_runs/test1 --save-pcap --quiet
```
```bash
bash lab/collect.sh test1 test
```

## 4. Label the flows
**[Windows]**
```powershell
.\.venv\Scripts\python.exe scripts/label_lab.py
```
It prints, per run, how many flows each test produced. A test with 0 flows means the
attack never reached the VM: check the `victim_ok` column of that run's `attacks.csv`.

## 5. Retrain and compare
**[Windows]** This takes about 10–20 minutes:
```powershell
.\.venv\Scripts\python.exe scripts/train_with_lab.py
```
It prints two tables, also saved in `reports/lab_training/summary.md`:
1. **CIC-IDS2017 test set:** the new model must not get much worse here.
2. **Held-out test run:** current model vs lab model, for each attack: share of flows alerted,
   noticed or missed, and named correctly. Normal traffic should stay clean.

Send me both tables before installing anything.

## 6. Install the new model (only if it's better)
```powershell
.\.venv\Scripts\python.exe scripts/train_with_lab.py --deploy
```
The previous model is kept as `models/detector_before_<version>.joblib`.

---

### What gets saved where
| File | Contents |
|---|---|
| `data/lab_runs/<run>/attacks.csv` | when each test ran, what it was, which tool, whether the VM was up |
| `data/lab_runs/<run>/flows.csv` | every flow (54 features + addresses), from the detector |
| `data/lab_runs/<run>/packets.pcap` | packet headers only, so flows can be rebuilt if the flow meter changes (`label_lab.py --from-pcap`) |
| `data/lab_runs/labelled.parquet` | all runs, labelled |
| `models/detector_lab.joblib` | the retrained detector |

### How flows are labelled
A flow gets the label of the test that was running when its connection opened. Later pieces
of a long connection keep that label, but a connection that opens with a fresh SYN never
inherits (Windows reuses port numbers within minutes). Flows between tests, or during a test
where the VM was unreachable, are dropped: better no example than a wrong one.

### Limits to mention in your report
- The lab is one victim, one attacker and a handful of tools: a better model on this lab
  doesn't prove it's better everywhere.
- Normal lab traffic is scripted (browsing, downloads, SSH sessions). Real users are messier,
  so keep checking false alarms on your Wi-Fi traffic.
- Adding lab data can cost some accuracy on CIC-IDS2017: the script reports both, so you can
  judge the trade-off.
