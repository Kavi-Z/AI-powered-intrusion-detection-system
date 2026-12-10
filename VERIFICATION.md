# Verifying the intrusion detection system

Three checks, from easiest to strongest:

| Part | What it proves | Time |
|---|---|---|
| A | The software works (automated tests) | 1 min |
| B | False alarms on your real, normal traffic | 30 min |
| C | Real attacks get detected (isolated lab) | about 45 min |

Each step says **where** to type the command:
- **[Windows]**: PowerShell, in the project folder `C:\Users\Kza\Desktop\Projects\AI Intrusion Detection`
- **[VM]**: a terminal inside the VirtualBox "Ubuntu 26.04." virtual machine
- **[WSL]**: the Ubuntu app on Windows (WSL)

Only run the attacks against your own lab VM. Never point them at other machines.

---

## Part A: automated tests

**[Windows]**
```powershell
cd "C:\Users\Kza\Desktop\Projects\AI Intrusion Detection"
```
```powershell
.\.venv\Scripts\Activate.ps1
```
```powershell
pytest -q
```
Expected result: `29 passed`. Keep this window open, with the venv active, for the next steps.

---

## Part B: false alarms on your normal traffic

**[Windows]** Start the capture, then use the laptop normally for 30 minutes (browse, YouTube, downloads):
```powershell
python scripts/live_capture.py --iface "Realtek RTL8852BE WiFi 6 802.11ax PCIe Adapter" --duration 1800 --quiet
```
It stops by itself and prints a summary like
`... -> 3,400 flows scored ...: 2 known-attack alerts, 3 anomalies, 0 rule alerts`.

**Write down:** the flows scored and the alert count. False-alarm rate = alerts ÷ flows; the target is about 0.1%.

If the rate is clearly higher, calibrate to your network and repeat the capture with the calibrated model:
```powershell
python scripts/calibrate_live.py
```
```powershell
python scripts/live_capture.py --iface "Realtek RTL8852BE WiFi 6 802.11ax PCIe Adapter" --duration 1800 --quiet --model models/detector_local.joblib
```

---

## Part C: real attacks in an isolated lab

```
 WSL Ubuntu (attacker)  ──►  VirtualBox Ubuntu VM 192.168.56.10 (victim: SSH + web server)
                  ▲
   detector on Windows, capturing "VirtualBox Host-Only Ethernet Adapter"
```
The host-only network exists only inside your laptop, so attack traffic never reaches your Wi-Fi.

### C1. Give the VM a lab network card (once)
The VM must be **powered off**. **[Windows]**
```powershell
& "C:\Program Files\Oracle\VirtualBox\VBoxManage.exe" modifyvm "Ubuntu 26.04." --nic2 hostonly --hostonlyadapter2 "VirtualBox Host-Only Ethernet Adapter"
```
(The VM's name really ends with a dot.) Its first card stays "bridged", so it keeps internet access for installing software. Now start the VM in VirtualBox.

### C2. Set up the victim
**[VM]** Install the SSH and web servers:
```bash
sudo apt update && sudo apt install -y openssh-server apache2
```
Create a lab user for the password-guessing test. Pick a password of your own; it only needs to *not* look like `guess0001`:
```bash
sudo adduser labuser
```
Find the new network card's name: it's the one with no IPv4 address, usually `enp0s8`.
```bash
ip -br addr
```
Give it the lab address permanently, replacing `enp0s8` if your name differs. (A quick `ip addr add`
does not last: Ubuntu's network manager wipes it within minutes, which broke the first lab run.)
```bash
sudo nmcli con add type ethernet ifname enp0s8 con-name lab ipv4.method manual ipv4.addresses 192.168.56.10/24 ipv6.method disabled
```
```bash
sudo nmcli con up lab
```
Then make sure the services run now and after reboots (both should say `active`):
```bash
sudo systemctl enable --now ssh apache2
```
```bash
systemctl is-active ssh apache2
```

### C3. Set up the attacker
**[WSL]**
```bash
sudo apt update && sudo apt install -y nmap hydra slowhttptest apache2-utils nikto curl
```
Check that WSL can reach the VM:
```bash
ping -c 3 192.168.56.10
```
If the ping fails, stop and tell me the output.

### C4. Start the detector
**[Windows]** Use a second PowerShell window, with the venv active:
```powershell
python scripts/live_capture.py --iface "VirtualBox Host-Only Ethernet Adapter" --out data/lab
```
Leave it running. Alerts appear here as the tests run. You can also open the dashboard's **Live capture** mode,
but it reads `data/live`, so the terminal is the place to watch this run.

### C5. Run the attacks
**[WSL]**
```bash
cd "/mnt/c/Users/Kza/Desktop/Projects/AI Intrusion Detection"
```
```bash
bash lab/attacker.sh 192.168.56.10
```
It asks for your WSL password once (for `sudo nmap`), then runs these tests with a 90-second pause between them, about 25 minutes in total:

| Test | Tool | Expected |
|---|---|---|
| normal | curl (web page requests) | no alerts |
| port_scan | `nmap -sS`, 1,000 ports | PortScan |
| service_scan | `nmap -sV`, top 100 ports | PortScan |
| ssh_brute | `hydra`, 200 wrong passwords | BruteForce |
| slowloris | `slowhttptest`, 500 slow connections | DoS |
| http_flood | `ab`, 20,000 requests | DoS |
| web_scan | `nikto`, 3 minutes | WebAttack |

Each test's start and end time is saved to `data/lab/attacks.csv`.

### C6. Score the run
When the script says "All tests finished", wait 2 minutes, then press **Ctrl+C** in the detector window (C4). That scores the flows still open. Then, **[Windows]**:
```powershell
python scripts/score_lab.py
```
It prints a table and writes `reports/lab/summary.md`:
- **outcome:** DETECTED or MISSED for attacks; PASS or false alarms for normal traffic;
- **alerts by:** which detector fired (`attack` or `anomaly` = ML model, `rule` = cross-flow rule);
- **detected after:** seconds from the test's start until the first alert was actually raised;
- **outside the test windows:** false alarms while nothing was running.

The alerts for each test are saved as `reports/lab/<test>_alerts.csv`.
Send me the table and we'll interpret it together. A MISSED result is still a useful finding for the report.

### C7. Clean up
**[VM]** Remove the lab user:
```bash
sudo deluser --remove-home labuser
```
To repeat the run, delete `data/lab` first so the old results don't mix with the new ones. **[Windows]**
```powershell
Remove-Item -Recurse data/lab
```
