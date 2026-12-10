"""Labelling rules for lab runs (src/ids/lab.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ids.lab import label_run  # noqa: E402

V, A = "192.168.56.10", "192.168.56.1"


def write_run(tmp_path, flows):
    pd.DataFrame([
        {"name": "normal_1", "start": 100, "end": 160, "expected": "Benign", "profile": "train", "victim_ok": "yes"},
        {"name": "http_flood", "start": 200, "end": 260, "expected": "DoS", "profile": "train", "victim_ok": "yes"},
        {"name": "web_scan", "start": 300, "end": 330, "expected": "WebAttack", "profile": "train", "victim_ok": "yes"},
        {"name": "slow", "start": 400, "end": 420, "expected": "DoS", "profile": "train", "victim_ok": "no"},
    ]).to_csv(tmp_path / "attacks.csv", index=False)
    rows = [{"timestamp": t, "src_ip": s, "src_port": sp, "dst_ip": d, "dst_port": dp, "Protocol": 6, "syn_start": syn}
            for t, s, sp, d, dp, syn in flows]
    pd.DataFrame(rows).to_csv(tmp_path / "flows.csv", index=False)
    return label_run(tmp_path).set_index("timestamp")


def test_labels_by_window_and_drops_the_uncertain(tmp_path):
    df = write_run(tmp_path, [
        (120, A, 50000, V, 80, 1),            # normal browsing
        (210, A, 50001, V, 80, 1),            # flood
        (180, A, 50002, V, 80, 1),            # between tests: dropped
        (410, A, 50003, V, 80, 1),            # victim was down: dropped
        (215, A, 5353, "224.0.0.251", 5353, 0),  # background chatter: normal
    ])
    assert df.loc[120, "family"] == "Benign" and df.loc[210, "family"] == "DoS"
    assert 180 not in df.index and 410 not in df.index
    assert df.loc[215, "test"] == "background" and df.loc[215, "label"] == 0


def test_continuation_inherits_but_reused_port_does_not(tmp_path):
    df = write_run(tmp_path, [
        (210, A, 50001, V, 80, 1),            # flood connection opens
        (290, V, 80, A, 50001, 0),            # its leftover piece, after the window: still DoS
        (305, A, 50001, V, 80, 1),            # same port reused by a NEW connection in web_scan
    ])
    assert df.loc[290, "family"] == "DoS"
    assert df.loc[305, "family"] == "WebAttack"
