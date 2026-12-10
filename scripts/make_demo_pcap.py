"""Generate a small SYNTHETIC capture file for testing the live pipeline
without Npcap or a real network.

    python scripts/make_demo_pcap.py            # -> samples/demo_traffic.pcap
    python scripts/live_capture.py --pcap samples/demo_traffic.pcap

Contents (IPs are documentation/private ranges, nothing real):
  * normal-looking traffic: HTTPS-style downloads and DNS lookups
  * a TCP SYN port scan of 300 ports (closed ports answer with RST)
  * an SSH password-guessing burst (many short logins to port 22)

This is hand-made traffic, not a real attack capture: it checks that packets
flow through the flow meter and detector correctly. It is NOT evidence of
how well the model works on real networks.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

from scapy.layers.inet import IP, TCP, UDP
from scapy.layers.l2 import Ether
from scapy.packet import Raw
from scapy.utils import wrpcap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "samples" / "demo_traffic.pcap"

CLIENT, SERVER, DNS = "192.168.1.20", "203.0.113.10", "192.168.1.1"
ATTACKER, VICTIM = "198.51.100.66", "192.168.1.30"
rng = random.Random(7)
packets = []


def add(t, src, dst, sport, dport, flags=None, payload=0, udp=False):
    l4 = UDP(sport=sport, dport=dport) if udp else TCP(sport=sport, dport=dport, flags=flags or "A",
                                                       window=64240)
    p = Ether(src="02:00:00:00:00:01", dst="02:00:00:00:00:02") / IP(src=src, dst=dst) / l4
    if payload:
        p = p / Raw(b"\x00" * payload)
    p = Ether(bytes(p))
    p.time = t
    packets.append(p)


def https_download(t, sport, size):
    add(t, CLIENT, SERVER, sport, 443, "S")
    t += rng.uniform(0.01, 0.04); add(t, SERVER, CLIENT, 443, sport, "SA")
    t += 0.001; add(t, CLIENT, SERVER, sport, 443, "A")
    t += 0.002; add(t, CLIENT, SERVER, sport, 443, "PA", rng.randint(300, 600))      # request
    sent = 0
    while sent < size:
        chunk = min(1448, size - sent)
        t += rng.uniform(0.0005, 0.01); add(t, SERVER, CLIENT, 443, sport, "A", chunk)
        sent += chunk
        if rng.random() < 0.5:
            t += 0.0003; add(t, CLIENT, SERVER, sport, 443, "A")
    t += rng.uniform(0.05, 0.3); add(t, CLIENT, SERVER, sport, 443, "FA")
    t += 0.02; add(t, SERVER, CLIENT, 443, sport, "FA")
    t += 0.001; add(t, CLIENT, SERVER, sport, 443, "A")
    return t


def dns_lookup(t, sport):
    add(t, CLIENT, DNS, sport, 53, payload=rng.randint(28, 45), udp=True)
    add(t + rng.uniform(0.005, 0.05), DNS, CLIENT, 53, sport, payload=rng.randint(60, 200), udp=True)


def main():
    t = 1_765_000_000.0
    sport = 50000
    for _ in range(120):                                   # normal browsing
        dns_lookup(t, 40000 + sport % 20000)
        https_download(t + 0.06, sport, rng.choice([2_000, 15_000, 60_000, 120_000]))
        sport += 1
        t += rng.uniform(0.2, 2.0)

    t0 = t
    for i, port in enumerate(rng.sample(range(1, 10000), 300)):   # SYN port scan
        ts = t0 + i * 0.002
        add(ts, ATTACKER, VICTIM, 61000, port, "S")
        add(ts + 0.0004, VICTIM, ATTACKER, port, 61000, "RA")

    t = t0 + 2
    for i in range(80):                                    # SSH password guessing
        sp = 52000 + i
        add(t, ATTACKER, VICTIM, sp, 22, "S"); add(t + 0.001, VICTIM, ATTACKER, 22, sp, "SA")
        add(t + 0.002, ATTACKER, VICTIM, sp, 22, "A")
        add(t + 0.01, VICTIM, ATTACKER, 22, sp, "PA", 41)            # server banner
        add(t + 0.02, ATTACKER, VICTIM, sp, 22, "PA", 21)            # client banner
        add(t + 0.05, ATTACKER, VICTIM, sp, 22, "PA", 1400)          # key exchange
        add(t + 0.07, VICTIM, ATTACKER, 22, sp, "PA", 1100)
        add(t + 0.12, ATTACKER, VICTIM, sp, 22, "PA", 96)            # auth attempt
        add(t + 0.45, VICTIM, ATTACKER, 22, sp, "PA", 64)            # failure
        add(t + 0.46, ATTACKER, VICTIM, sp, 22, "FA"); add(t + 0.47, VICTIM, ATTACKER, 22, sp, "FA")
        t += 0.6

    packets.sort(key=lambda p: p.time)
    OUT.parent.mkdir(exist_ok=True)
    wrpcap(str(OUT), packets)
    print(f"Wrote {len(packets):,} packets to {OUT}")


if __name__ == "__main__":
    sys.exit(main())
