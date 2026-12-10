"""The fast packet decoder must agree with scapy, packet by packet."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ids.capture import SNAPLEN, parse_raw  # noqa: E402
from ids.flowmeter import load_scapy_layers, parse_packet  # noqa: E402


def packets():
    load_scapy_layers()
    from scapy.layers.inet import ICMP, IP, TCP, UDP
    from scapy.layers.inet6 import IPv6
    from scapy.layers.l2 import Dot1Q, Ether

    eth = dict(src="02:00:00:00:00:01", dst="02:00:00:00:00:02")
    v4, v6 = IP(src="10.0.0.1", dst="10.0.0.2"), IPv6(src="fe80::1", dst="2001:db8::2")
    for ip in (v4, v6):
        for flags in ("S", "SA", "A", "PA", "FA", "R"):
            for size in (0, 1, 18, 1448):
                yield Ether(**eth) / ip / TCP(sport=1234, dport=80, flags=flags, window=501,
                                             options=[("NOP", None)] * 12) / (b"x" * size)
        yield Ether(**eth) / ip / UDP(sport=53, dport=5353) / (b"y" * 99)
    yield Ether(**eth) / Dot1Q(vlan=5) / v4 / TCP(sport=1, dport=2, flags="S")
    yield Ether(**eth) / v4 / TCP(sport=1, dport=2, flags="A") / (b"\0" * 6)
    yield Ether(**eth) / v4 / ICMP()


def test_fast_decoder_matches_scapy():
    from scapy.layers.l2 import Ether

    n = 0
    for pkt in packets():
        raw = bytes(pkt)
        slow = Ether(raw)
        slow.time = 12.5
        assert parse_raw(raw[:SNAPLEN], 12.5, len(raw)) == parse_packet(slow), pkt.summary()
        n += 1
    assert n > 45


def test_broken_packets_are_ignored():
    assert parse_raw(b"", 0, 0) is None
    assert parse_raw(b"\0" * 12 + b"\x08\x00\x45", 0, 15) is None
