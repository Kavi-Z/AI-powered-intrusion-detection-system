"""Turn network packets into flow features, the way CIC-IDS2017 did.

CIC-IDS2017 was produced by CICFlowMeter-V3 (Java). The live model must be
fed numbers computed the same way, so this re-implements its definitions,
including quirks verified against the training data (see "Live capture" in
the README for how each convention was checked):

  * a flow = packets between two endpoints with one protocol (TCP/UDP),
    in both directions; "forward" is the direction of the first packet
  * a flow ends when a FIN packet is seen (the packet is included), or when
    a packet arrives more than 120 s after the flow started (that packet
    starts a new flow)
  * packet length = transport payload bytes (headers excluded)
  * times are in MICROseconds; std/variance are sample statistics (n-1)
  * the overall packet-length statistics (Packet Length Mean/Std/Variance,
    Avg Packet Size) count the FIRST packet twice. Matches 99.99% of rows
  * active/idle: a gap > 5 s between packets closes an active period
  * Down/Up Ratio uses integer division; Subflow features equal the totals
  * single-packet flows are not emitted: CIC-IDS2017 contains none, so the
    model has never seen one (they are counted in FlowMeter.dropped_single)

Not reproduced (see config.LIVE_UNRELIABLE): TCP flag features and header
lengths, which the original tool computed with bugs. The live model doesn't
use them.

Works with live capture (scapy + Npcap) and with pcap files.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field

FLOW_TIMEOUT = 120.0      # seconds, from flow start
ACTIVITY_TIMEOUT = 5.0    # seconds, gap that separates active periods
US = 1_000_000            # seconds -> microseconds


@dataclass
class Pkt:
    ts: float
    src: str
    dst: str
    sport: int
    dport: int
    proto: int
    payload: int
    fin: bool = False
    window: int | None = None
    syn: bool = False                    # SYN without ACK: a client opening a connection


def load_scapy_layers() -> None:
    """Register Ethernet/IP/TCP/UDP dissectors. Must run before reading a pcap,
    or scapy can't decode the link layer and returns raw bytes."""
    import scapy.layers.inet  # noqa: F401
    import scapy.layers.inet6  # noqa: F401
    import scapy.layers.l2  # noqa: F401


def parse_packet(pkt) -> Pkt | None:
    """scapy packet -> Pkt (IPv4/IPv6 with TCP/UDP), else None."""
    from scapy.layers.inet import IP, TCP, UDP
    from scapy.layers.inet6 import IPv6

    if IP in pkt:
        ip = pkt[IP]
        src, dst, proto = ip.src, ip.dst, ip.proto
        ip_payload = (ip.len or len(ip)) - ip.ihl * 4
    elif IPv6 in pkt:
        ip = pkt[IPv6]
        src, dst, proto = ip.src, ip.dst, ip.nh
        ip_payload = ip.plen if ip.plen is not None else len(ip.payload)
    else:
        return None

    if TCP in pkt:
        t = pkt[TCP]
        payload = ip_payload - t.dataofs * 4  # from IP length: ignores Ethernet padding
        return Pkt(float(pkt.time), src, dst, t.sport, t.dport, 6, max(payload, 0),
                   fin=bool(t.flags & 0x01), window=t.window, syn=(int(t.flags) & 0x12) == 0x02)
    if UDP in pkt:
        u = pkt[UDP]
        payload = (u.len - 8) if u.len else len(u.payload)
        return Pkt(float(pkt.time), src, dst, u.sport, u.dport, 17, max(payload, 0))
    return None


class _Stats:
    """Running sum/min/max/std (sample) like Apache Commons SummaryStatistics."""
    __slots__ = ("n", "sum", "sumsq", "min", "max")

    def __init__(self):
        self.n, self.sum, self.sumsq, self.min, self.max = 0, 0.0, 0.0, math.inf, -math.inf

    def add(self, x: float):
        self.n += 1
        self.sum += x
        self.sumsq += x * x
        self.min = min(self.min, x)
        self.max = max(self.max, x)

    @property
    def mean(self) -> float:
        return self.sum / self.n if self.n else 0.0

    @property
    def var(self) -> float:
        if self.n < 2:
            return 0.0
        return max((self.sumsq - self.sum * self.sum / self.n) / (self.n - 1), 0.0)

    @property
    def std(self) -> float:
        return math.sqrt(self.var)

    def mn(self) -> float:
        return self.min if self.n else 0.0

    def mx(self) -> float:
        return self.max if self.n else 0.0


@dataclass
class Flow:
    first: Pkt
    fwd_len: _Stats = field(default_factory=_Stats)
    bwd_len: _Stats = field(default_factory=_Stats)
    all_len: _Stats = field(default_factory=_Stats)     # first packet counted twice
    flow_iat: _Stats = field(default_factory=_Stats)
    fwd_iat: _Stats = field(default_factory=_Stats)
    bwd_iat: _Stats = field(default_factory=_Stats)
    active: _Stats = field(default_factory=_Stats)
    idle: _Stats = field(default_factory=_Stats)
    fwd_data_pkts: int = 0
    init_fwd_win: int = -1
    init_bwd_win: int = -1

    def __post_init__(self):
        p = self.first
        self.src, self.dst, self.sport, self.dport, self.proto = p.src, p.dst, p.sport, p.dport, p.proto
        self.start = self.last = p.ts
        self.fwd_last = p.ts
        self.bwd_last: float | None = None
        self.start_active = self.end_active = p.ts
        self.all_len.add(p.payload)  # the CICFlowMeter-V3 double count
        self._add(p, forward=True, first=True)

    def is_forward(self, p: Pkt) -> bool:
        return (p.src, p.sport) == (self.src, self.sport)

    def add(self, p: Pkt):
        # active/idle bookkeeping happens before the packet is added (as in V3)
        if p.ts - self.end_active > ACTIVITY_TIMEOUT:
            if self.end_active - self.start_active > 0:
                self.active.add((self.end_active - self.start_active) * US)
            self.idle.add((p.ts - self.end_active) * US)
            self.start_active = self.end_active = p.ts
        else:
            self.end_active = p.ts
        self.flow_iat.add((p.ts - self.last) * US)
        self.last = p.ts
        self._add(p, forward=self.is_forward(p), first=False)

    def _add(self, p: Pkt, forward: bool, first: bool):
        self.all_len.add(p.payload)
        if forward:
            self.fwd_len.add(p.payload)
            if p.payload >= 1:
                self.fwd_data_pkts += 1
            if not first:
                self.fwd_iat.add((p.ts - self.fwd_last) * US)
            self.fwd_last = p.ts
            if self.init_fwd_win < 0 and p.window is not None:
                self.init_fwd_win = p.window
        else:
            self.bwd_len.add(p.payload)
            if self.bwd_last is not None:
                self.bwd_iat.add((p.ts - self.bwd_last) * US)
            self.bwd_last = p.ts
            if self.init_bwd_win < 0 and p.window is not None:
                self.init_bwd_win = p.window

    def features(self) -> dict:
        dur_us = (self.last - self.start) * US
        dur_s = dur_us / US
        n_f, n_b = self.fwd_len.n, self.bwd_len.n
        n = n_f + n_b
        bytes_total = self.fwd_len.sum + self.bwd_len.sum

        def rate(x):
            return x / dur_s if dur_s > 0 else 0.0

        f = {
            "flow_id": f"{self.src}-{self.dst}-{self.sport}-{self.dport}-{self.proto}",
            "timestamp": self.start,
            "src_ip": self.src, "src_port": self.sport, "dst_ip": self.dst, "dst_port": self.dport,
            "Protocol": self.proto,
            "syn_start": int(self.first.syn),   # opened by a SYN: a new connection, not a leftover piece
            "Flow Duration": dur_us,
            "Total Fwd Packets": n_f, "Total Backward Packets": n_b,
            "Fwd Packets Length Total": self.fwd_len.sum, "Bwd Packets Length Total": self.bwd_len.sum,
            "Fwd Packet Length Max": self.fwd_len.mx(), "Fwd Packet Length Min": self.fwd_len.mn(),
            "Fwd Packet Length Mean": self.fwd_len.mean, "Fwd Packet Length Std": self.fwd_len.std,
            "Bwd Packet Length Max": self.bwd_len.mx(), "Bwd Packet Length Min": self.bwd_len.mn(),
            "Bwd Packet Length Mean": self.bwd_len.mean, "Bwd Packet Length Std": self.bwd_len.std,
            "Flow Bytes/s": rate(bytes_total), "Flow Packets/s": rate(n),
            "Flow IAT Mean": self.flow_iat.mean, "Flow IAT Std": self.flow_iat.std,
            "Flow IAT Max": self.flow_iat.mx(), "Flow IAT Min": self.flow_iat.mn(),
            "Fwd IAT Total": self.fwd_iat.sum, "Fwd IAT Mean": self.fwd_iat.mean,
            "Fwd IAT Std": self.fwd_iat.std, "Fwd IAT Max": self.fwd_iat.mx(), "Fwd IAT Min": self.fwd_iat.mn(),
            "Bwd IAT Total": self.bwd_iat.sum, "Bwd IAT Mean": self.bwd_iat.mean,
            "Bwd IAT Std": self.bwd_iat.std, "Bwd IAT Max": self.bwd_iat.mx(), "Bwd IAT Min": self.bwd_iat.mn(),
            "Fwd Packets/s": rate(n_f), "Bwd Packets/s": rate(n_b),
            "Packet Length Min": self.all_len.mn(), "Packet Length Max": self.all_len.mx(),
            "Packet Length Mean": self.all_len.mean, "Packet Length Std": self.all_len.std,
            "Packet Length Variance": self.all_len.var,
            "Down/Up Ratio": n_b // n_f if n_f else 0,
            "Avg Packet Size": self.all_len.sum / n if n else 0.0,
            "Avg Fwd Segment Size": self.fwd_len.mean, "Avg Bwd Segment Size": self.bwd_len.mean,
            "Subflow Fwd Packets": n_f, "Subflow Fwd Bytes": self.fwd_len.sum,
            "Subflow Bwd Packets": n_b, "Subflow Bwd Bytes": self.bwd_len.sum,
            "Init Fwd Win Bytes": self.init_fwd_win, "Init Bwd Win Bytes": self.init_bwd_win,
            "Fwd Act Data Packets": self.fwd_data_pkts,
            "Active Mean": self.active.mean, "Active Std": self.active.std,
            "Active Max": self.active.mx(), "Active Min": self.active.mn(),
            "Idle Mean": self.idle.mean, "Idle Std": self.idle.std,
            "Idle Max": self.idle.mx(), "Idle Min": self.idle.mn(),
        }
        return f


def _key(p: Pkt) -> tuple:
    a, b = (p.src, p.sport), (p.dst, p.dport)
    return (p.proto,) + ((a, b) if a <= b else (b, a))


class FlowMeter:
    """Feed packets with add(); collect finished flows with pop_finished().

    pop_started() returns every new connection as soon as its first packet is
    seen (who, to where, when). For TCP that means a SYN: replies, leftovers after
    a FIN and flows split by the 120 s timeout are not new connections. The cross-flow
    rules use it, so scans and password guessing are flagged in seconds instead of when flows end.

    Thread-safe: a capture thread can call add() while another thread pops.
    """

    def __init__(self, flow_timeout: float = FLOW_TIMEOUT, min_packets: int = 2):
        self.flow_timeout = flow_timeout
        self.min_packets = min_packets
        self.active: dict[tuple, Flow] = {}
        self.finished: list[dict] = []
        self.started: list[dict] = []
        self.packets = 0
        self.skipped = 0
        self.dropped_single = 0
        self._lock = threading.Lock()

    def _finish(self, flow: Flow):
        if flow.fwd_len.n + flow.bwd_len.n >= self.min_packets:
            self.finished.append(flow.features())
        else:
            self.dropped_single += 1

    def add(self, p: Pkt | None):
        if p is None:
            self.skipped += 1
            return
        with self._lock:
            self.packets += 1
            k = _key(p)
            flow = self.active.get(k)
            if flow is not None and p.ts - flow.start > self.flow_timeout:
                self._finish(flow)
                flow = None
            if flow is None:
                flow = Flow(p)
                self.active[k] = flow
                if p.syn or p.proto != 6:
                    self.started.append({"timestamp": p.ts, "src_ip": p.src, "dst_ip": p.dst,
                                         "dst_port": p.dport, "protocol": p.proto})
            else:
                flow.add(p)
            if p.fin:
                self._finish(flow)
                del self.active[k]

    def add_scapy(self, pkt):
        self.add(parse_packet(pkt))

    def expire(self, now: float):
        """Finish flows that would time out anyway (started > flow_timeout ago)."""
        with self._lock:
            old = [k for k, f in self.active.items() if now - f.start > self.flow_timeout]
            for k in old:
                self._finish(self.active.pop(k))

    def flush(self):
        """Finish every open flow (e.g. at the end of a pcap or on Ctrl+C)."""
        with self._lock:
            for f in self.active.values():
                self._finish(f)
            self.active.clear()

    def pop_finished(self) -> list[dict]:
        with self._lock:
            out, self.finished = self.finished, []
        return out

    def pop_started(self) -> list[dict]:
        with self._lock:
            out, self.started = self.started, []
        return out


def flows_from_pcap(path: str) -> list[dict]:
    """Read a pcap/pcapng file and return all flows (no Npcap needed)."""
    from scapy.utils import PcapReader

    load_scapy_layers()
    meter = FlowMeter()
    with PcapReader(str(path)) as reader:
        for pkt in reader:
            meter.add_scapy(pkt)
    meter.flush()
    return meter.pop_finished()
