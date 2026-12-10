"""Turn lab runs (lab/collect.sh + live_capture.py) into labelled training data.

A run folder data/lab_runs/<run>/ holds:
  attacks.csv    when each test ran and what it was (written by lab/collect.sh)
  flows.csv      every flow the detector saw (written by live_capture.py)
  packets.pcap   packet headers, if captured with --save-pcap (lets flows be rebuilt)

Labelling rules, in order:
  1. a flow that doesn't involve the victim is normal background traffic (Benign)
  2. a flow that continues a connection labelled in the last 5 minutes inherits
     that label: long connections are cut into several flows (FIN, 120 s timeout),
     and the later pieces belong to the attack that opened them. A flow that opens
     with a SYN is a NEW connection (Windows reuses port numbers within minutes),
     so it never inherits. Older runs without the syn_start column only inherit
     between test windows.
  3. a flow that starts inside a test's time window gets that test's label
  4. anything else between attacker and victim (between tests) is left unlabelled
     and dropped: better no example than a wrong one
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import DATA_DIR

LAB_RUNS_DIR = DATA_DIR / "lab_runs"
VICTIM = "192.168.56.10"
SLACK = 2.0          # seconds around each test window
INHERIT = 300.0      # seconds a connection's label is remembered


def load_flows(run_dir: Path, from_pcap: bool = False) -> pd.DataFrame:
    pcap = run_dir / "packets.pcap"
    if from_pcap and pcap.exists():
        from .capture import flows_from_header_pcap
        return pd.DataFrame(flows_from_header_pcap(pcap))
    return pd.read_csv(run_dir / "flows.csv", low_memory=False)


def label_run(run_dir: Path, victim: str = VICTIM, from_pcap: bool = False) -> pd.DataFrame:
    """All labelled flows of one run, with columns label, family, test, run, profile."""
    run_dir = Path(run_dir)
    tests = pd.read_csv(run_dir / "attacks.csv")
    if "profile" not in tests:
        tests["profile"] = "train"
    if "victim_ok" not in tests:
        tests["victim_ok"] = "yes"
    flows = load_flows(run_dir, from_pcap).sort_values("timestamp").reset_index(drop=True)

    test_col, fam_col = [], []
    memory: dict[tuple, tuple] = {}            # connection -> (test, family, last seen)
    starts, ends = tests["start"].to_numpy() - SLACK, tests["end"].to_numpy() + SLACK
    has_syn = "syn_start" in flows
    if not has_syn:
        flows["syn_start"] = 0
    for f in flows[["timestamp", "src_ip", "src_port", "dst_ip", "dst_port", "Protocol", "syn_start"]].itertuples(index=False):
        if victim not in (f.src_ip, f.dst_ip):
            test_col.append("background"); fam_col.append("Benign")
            continue
        conn = (f.Protocol,) + tuple(sorted([(f.src_ip, f.src_port), (f.dst_ip, f.dst_port)]))
        prev = memory.get(conn)
        inside = (starts <= f.timestamp) & (f.timestamp <= ends)
        continues = bool(prev) and f.timestamp - prev[2] <= INHERIT and (
            not f.syn_start if has_syn else not inside.any())
        if continues:
            label = prev[:2]
        else:
            if inside.any():
                t = tests[inside].iloc[0]
                label = (t["name"], t["expected"]) if t["victim_ok"] == "yes" else ("victim_down", None)
            else:
                label = ("between_tests", None)
        memory[conn] = (*label, f.timestamp)
        test_col.append(label[0]); fam_col.append(label[1])

    flows["test"], flows["family"] = test_col, fam_col
    flows = flows[flows["family"].notna()].copy()
    flows["label"] = (flows["family"] != "Benign").astype(int)
    flows["run"] = run_dir.name
    flows["profile"] = tests["profile"].iloc[0]
    return flows


def find_runs(dirs: list[Path] | None = None) -> list[Path]:
    """Run folders: every data/lab_runs/* with attacks.csv and flows.csv, plus extra dirs."""
    found = sorted(p for p in LAB_RUNS_DIR.glob("*") if (p / "attacks.csv").exists() and (p / "flows.csv").exists())
    return found + [Path(d) for d in (dirs or [])]
