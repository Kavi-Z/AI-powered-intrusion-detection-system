"""Tests for the cross-flow rules (port scan, host sweep, brute force)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ids.rules import RuleConfig, RuleEngine  # noqa: E402

ATT, VIC = "198.51.100.66", "192.168.1.30"


def flow(ts, src, dst, port):
    return {"timestamp": ts, "src_ip": src, "dst_ip": dst, "dst_port": port}


def test_port_scan_fires_once():
    r = RuleEngine()
    alerts = r.update([flow(i * 0.01, ATT, VIC, 1000 + i) for i in range(300)])
    assert len(alerts) == 1
    a = alerts[0]
    assert a["family"] == "PortScan" and a["rule"] == "port_scan" and a["src_ip"] == ATT
    assert "different ports" in a["reasons"][0]["text"]


def test_slow_scan_outside_window_is_quiet():
    r = RuleEngine(RuleConfig(window=60))
    assert r.update([flow(i * 5.0, ATT, VIC, 1000 + i) for i in range(40)]) == []   # 1 port / 5 s


def test_host_sweep():
    r = RuleEngine()
    alerts = r.update([flow(i * 0.1, ATT, f"10.0.0.{i}", 445) for i in range(1, 40)])
    assert [a["rule"] for a in alerts] == ["host_sweep"]


def test_ssh_brute_force():
    r = RuleEngine()
    alerts = r.update([flow(i * 0.6, ATT, VIC, 22) for i in range(30)])
    assert len(alerts) == 1 and alerts[0]["family"] == "BruteForce" and "SSH" in alerts[0]["reasons"][0]["text"]


def test_normal_browsing_is_quiet():
    r = RuleEngine()
    flows = [flow(i * 0.5, "192.168.1.20", f"203.0.113.{i % 25}", 443) for i in range(200)]
    assert r.update(flows) == []          # many connections, but few hosts and one port


def test_cooldown_then_fires_again():
    r = RuleEngine(RuleConfig(cooldown=300))
    assert len(r.update([flow(i * 0.01, ATT, VIC, 1000 + i) for i in range(40)])) == 1
    assert r.update([flow(10 + i * 0.01, ATT, VIC, 2000 + i) for i in range(40)]) == []
    assert len(r.update([flow(400 + i * 0.01, ATT, VIC, 3000 + i) for i in range(40)])) == 1


def test_slow_brute_force_over_five_minutes():
    r = RuleEngine()
    alerts = r.update([flow(i * 10.0, ATT, VIC, 22) for i in range(36)])        # 6 per minute, like hydra
    assert len(alerts) == 1 and "15 SSH connections" in alerts[0]["reasons"][0]["text"]


def test_few_ssh_logins_are_quiet():
    r = RuleEngine()
    assert r.update([flow(i * 25.0, "192.168.1.20", VIC, 22) for i in range(12)]) == []   # 12 in 5 min


def test_rules_fire_on_flow_starts_before_flows_end():
    from ids.flowmeter import FlowMeter, Pkt
    m, r = FlowMeter(), RuleEngine()
    for i in range(40):                                                         # SYN scan, no FIN ever
        m.add(Pkt(100 + i * 0.01, ATT, VIC, 40000, 1000 + i, 6, 0, syn=True))
    assert m.pop_finished() == []                                               # model still waiting
    alerts = r.update(m.pop_started())
    assert [a["rule"] for a in alerts] == ["port_scan"]


def test_old_logins_are_not_reported_again_by_other_traffic():
    """Lab run 2: a web flood re-raised the SSH alert 4 minutes after the logins stopped."""
    r = RuleEngine(RuleConfig(cooldown=100))
    assert len(r.update([flow(i * 5.0, ATT, VIC, 22) for i in range(20)])) == 1
    assert r.update([flow(250 + i * 0.01, ATT, VIC, 80) for i in range(500)]) == []


def test_replies_do_not_make_the_victim_a_scanner():
    """Lab run 2: server packets seen first (lost or split flows) looked like a scan by the victim."""
    from ids.flowmeter import FlowMeter, Pkt
    m = FlowMeter()
    for i in range(60):
        m.add(Pkt(i * 0.01, VIC, ATT, 80, 50000 + i, 6, 1448))
    assert RuleEngine().update(m.pop_started()) == []


def test_large_flood_is_processed_quickly():
    import time
    r, t = RuleEngine(), time.perf_counter()
    r.update([flow(i * 0.001, ATT, VIC, 80) for i in range(50_000)])
    assert time.perf_counter() - t < 5
