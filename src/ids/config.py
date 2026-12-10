"""Central paths and settings, so every script agrees on where things live."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
# Where raw files may live: the manually downloaded Parquet set, or the Kaggle CSVs
RAW_DIRS = [ROOT / "Dataset", RAW_DIR]
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

KAGGLE_DATASET = "chethuhn/network-intrusion-dataset"
CLEAN_FILE = PROCESSED_DIR / "cicids2017_clean.parquet"

LABEL_COL = "Label"

# Features that describe the *machines' TCP configuration* (operating system,
# TCP options) more than the *behaviour* of the traffic. In CIC-IDS2017 the
# attackers all ran from the same lab machines, so these can act as a shortcut
# ("Kali's default window size = attack") that won't hold on a real network.
# See Engelen et al. 2021 and Arp et al. 2022 ("Dos and Don'ts of ML in security").
ENV_FEATURES = ["Init Fwd Win Bytes", "Init Bwd Win Bytes", "Fwd Seg Size Min"]

# Features our own flow meter (src/ids/flowmeter.py) can't reproduce the way the
# CIC-IDS2017 tool (CICFlowMeter-V3, Java) computed them, so a model meant for
# live traffic must not use them:
#   * the 10 TCP flag features: in the dataset they are 0/1 with impossible
#     combinations (59% of TCP flows are "PSH without ACK"), i.e. a flag-parsing bug
#   * header lengths: UDP flows show 20 or 32 bytes per packet, but a UDP header is 8
LIVE_UNRELIABLE = [
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count",
    "URG Flag Count", "CWE Flag Count", "ECE Flag Count", "Fwd PSH Flags", "Fwd URG Flags",
    "Fwd Header Length", "Bwd Header Length",
]

FAMILY_ORDER =["Benign", "DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot", "Rare"]

# Map the raw CIC-IDS2017 labels to attack families. Tiny classes are grouped
# so the model has a fighting chance; the original label is kept as well.
LABEL_FAMILY = {
    "Benign": "Benign",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
    "Bot": "Bot",
    "Web Attack Brute Force": "WebAttack",
    "Web Attack XSS": "WebAttack",
    "Web Attack Sql Injection": "WebAttack",
    "Infiltration": "Rare",
    "Heartbleed": "Rare",
}

# Which weekday each raw CSV was captured on (used for time-based splits).
FILE_DAY = {
    "Monday": "Mon",
    "Tuesday": "Tue",
    "Wednesday": "Wed",
    "Thursday": "Thu",
    "Friday": "Fri",
}
