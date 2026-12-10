"""Flow meter tests with hand-built packets, so every expected value is known.

    pytest -q tests/test_flowmeter.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ids.flowmeter import FlowMeter, Pkt, flows_from_pcap  # noqa: E402

C, S = "10.0.0.2", "93.184.216.34"  # client, server


def tcp(ts, fwd=True, payload=0, fin=False, syn=False):
    if fwd:
        return Pkt(ts, C, S, 50000, 443, 6, payload, fin=fin, window=64240, syn=syn)
    return Pkt(ts, S, C, 443, 50000, 6, payload, fin=fin, window=65535)


def one_flow(packets) -> dict:
    m = FlowMeter()
    for p in packets:
        m.add(p)
    m.flush()
    flows = m.pop_finished()
    assert len(flows) == 1
    return flows[0]


def test_basic_tcp_flow():
    # client sends 0, 100, 300 bytes; server replies 0, 1000 bytes
    f = one_flow([
        tcp(0.000, True, 0), tcp(0.010, False, 0), tcp(0.020, True, 100),
        tcp(0.050, False, 1000), tcp(0.100, True, 300),
    ])
    assert f["Protocol"] == 6
    assert f["Flow Duration"] == pytest.approx(100_000)              # 0.1 s in microseconds
    assert (f["Total Fwd Packets"], f["Total Backward Packets"]) == (3, 2)
    assert f["Fwd Packets Length Total"] == 400 and f["Bwd Packets Length Total"] == 1000
    assert f["Fwd Packet Length Max"] == 300 and f["Fwd Packet Length Min"] == 0
    assert f["Fwd Packet Length Mean"] == pytest.approx(400 / 3)
    assert f["Fwd Packet Length Std"] == pytest.approx(152.7525, rel=1e-5)  # sample std of 0,100,300
    assert f["Bwd Packet Length Mean"] == 500
    assert f["Flow Bytes/s"] == pytest.approx(1400 / 0.1)
    assert f["Flow Packets/s"] == pytest.approx(5 / 0.1)
    assert f["Fwd Packets/s"] == pytest.approx(3 / 0.1)
    # IATs (microseconds)
    assert f["Flow IAT Min"] == pytest.approx(10_000) and f["Flow IAT Max"] == pytest.approx(50_000)
    assert f["Flow IAT Mean"] == pytest.approx(25_000)
    assert f["Fwd IAT Total"] == pytest.approx(100_000)
    assert f["Fwd IAT Min"] == pytest.approx(20_000) and f["Fwd IAT Max"] == pytest.approx(80_000)
    assert f["Bwd IAT Total"] == pytest.approx(40_000)
    assert f["Down/Up Ratio"] == 0                                    # 2 // 3
    assert f["Fwd Act Data Packets"] == 2
    assert f["Subflow Fwd Bytes"] == 400


def test_first_packet_counted_twice_in_overall_stats():
    # first packet 100 bytes, then 200 and 300: overall stats use 100,100,200,300
    f = one_flow([tcp(0.0, True, 100), tcp(0.01, False, 200), tcp(0.02, True, 300)])
    vals = [100, 100, 200, 300]
    mean = sum(vals) / 4
    var = sum((v - mean) ** 2 for v in vals) / 3
    assert f["Packet Length Mean"] == pytest.approx(mean)
    assert f["Packet Length Variance"] == pytest.approx(var)
    assert f["Packet Length Std"] == pytest.approx(math.sqrt(var))
    assert f["Avg Packet Size"] == pytest.approx(700 / 3)             # (sum incl. double) / real count
    assert f["Packet Length Min"] == 100 and f["Packet Length Max"] == 300
    # per-direction stats are NOT double counted
    assert f["Fwd Packet Length Mean"] == pytest.approx(200)


def test_fin_ends_flow_and_next_packet_starts_new_one():
    m = FlowMeter()
    for p in [tcp(0.0), tcp(0.01, False), tcp(0.02, True, 50, fin=True),
              tcp(0.03, False), tcp(0.04, True)]:
        m.add(p)
    done = m.pop_finished()
    assert len(done) == 1 and done[0]["Total Fwd Packets"] == 2       # FIN packet included
    m.flush()
    rest = m.pop_finished()
    assert len(rest) == 1
    assert rest[0]["src_ip"] == S                                      # new flow, server first


def test_flow_timeout_120s_from_start():
    m = FlowMeter(min_packets=1)
    m.add(tcp(0.0))
    m.add(tcp(60.0))
    m.add(tcp(121.0))                                                  # > 120 s after start
    done = m.pop_finished()
    assert len(done) == 1 and done[0]["Flow Duration"] == pytest.approx(60 * 1_000_000)


def test_active_idle_periods():
    # active 0 -> 1 s, idle 9 s, active 10 -> 12 s, idle 6 s, last packet at 18 s
    f = one_flow([tcp(t) for t in (0.0, 0.5, 1.0, 10.0, 11.0, 12.0, 18.0)])
    assert f["Idle Min"] == pytest.approx(6_000_000) and f["Idle Max"] == pytest.approx(9_000_000)
    assert f["Active Min"] == pytest.approx(1_000_000) and f["Active Max"] == pytest.approx(2_000_000)


def test_single_packet_flows_dropped_like_training_data():
    m = FlowMeter()
    m.add(Pkt(5.0, C, "8.8.8.8", 53000, 53, 17, 40))
    m.flush()
    assert m.pop_finished() == [] and m.dropped_single == 1
    m = FlowMeter(min_packets=1)                                       # can be switched off
    m.add(Pkt(5.0, C, "8.8.8.8", 53000, 53, 17, 40))
    m.flush()
    f = m.pop_finished()[0]
    assert f["Flow Duration"] == 0 and f["Flow Bytes/s"] == 0 and f["Flow IAT Mean"] == 0


def test_directions_are_kept_apart_by_ports():
    m = FlowMeter(min_packets=1)
    m.add(tcp(0.0))
    m.add(Pkt(0.1, C, S, 50001, 443, 6, 0))                            # different source port
    m.flush()
    assert len(m.pop_finished()) == 2


def test_pcap_round_trip(tmp_path):
    """Packets written to a real pcap file give the same features via scapy."""
    from scapy.layers.inet import IP, TCP
    from scapy.layers.l2 import Ether
    from scapy.packet import Raw
    from scapy.utils import wrpcap

    def mk(ts, fwd, payload, flags="A"):
        s, d, sp, dp = (C, S, 50000, 443) if fwd else (S, C, 443, 50000)
        p = Ether() / IP(src=s, dst=d) / TCP(sport=sp, dport=dp, flags=flags) / Raw(b"x" * payload)
        p = Ether(bytes(p))  # fill in lengths
        p.time = ts
        return p

    pkts = [mk(1.0, True, 0, "S"), mk(1.01, False, 0, "SA"), mk(1.02, True, 10),
            mk(1.05, False, 1000), mk(1.10, True, 0, "FA")]
    path = tmp_path / "t.pcap"
    wrpcap(str(path), pkts)
    flows = flows_from_pcap(str(path))
    assert len(flows) == 1
    f = flows[0]
    assert f["Fwd Packets Length Total"] == 10 and f["Bwd Packets Length Total"] == 1000
    assert f["Flow Duration"] == pytest.approx(100_000, abs=2)
    assert f["Init Fwd Win Bytes"] == 8192


def test_leftover_packets_after_fin_are_not_new_connections():
    m = FlowMeter()
    m.add(tcp(0.0, syn=True)); m.add(tcp(0.01, False)); m.add(tcp(0.02, True, fin=True))
    m.add(tcp(0.03, False))                                   # server's last ACK: a CIC "flow", not a connection
    starts = m.pop_started()
    assert len(starts) == 1 and starts[0]["src_ip"] == C
