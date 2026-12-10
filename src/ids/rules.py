"""Rules that look ACROSS flows, for attacks no single flow reveals.

They are fed connection STARTS (FlowMeter.pop_started), so they fire within
seconds of an attack beginning; the ML model has to wait for flows to end.

Stage 3 and the live tests showed the limit of per-flow machine learning: a
SYN port scan or SSH password guessing is made of flows that each look
ordinary (2 empty packets, or one short login). What gives them away is the
pattern: one source touching many ports, or logging in over and over.

These rules are deliberately simple and transparent, like the ones in
signature IDSs. Thresholds are adjustable; each rule fires once per
(attacker, target) and then stays quiet for a cooldown, so a scan of 10,000
ports is one alert, not 10,000.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass

# Services where repeated logins mean password guessing
AUTH_PORTS = {
    21: "FTP", 22: "SSH", 23: "Telnet", 25: "SMTP", 110: "POP3", 143: "IMAP", 389: "LDAP",
    445: "SMB", 1433: "MSSQL", 3306: "MySQL", 3389: "RDP", 5432: "PostgreSQL", 5900: "VNC",
}


@dataclass
class RuleConfig:
    window: float = 60.0            # seconds of flow history considered
    scan_ports: int = 30            # distinct ports on one host -> port scan
    sweep_hosts: int = 30           # distinct hosts on one port -> host sweep
    bruteforce_conns: int = 20      # connections to one login service within `window` -> brute force
    slow_window: float = 300.0      # longer window for slow password guessing
    slow_bruteforce_conns: int = 15 # connections to one login service within `slow_window`
    cooldown: float = 300.0         # seconds before the same rule/pair can fire again


class _Recent:
    """Distinct values seen recently, e.g. the ports one source tried on one host."""

    def __init__(self):
        self.seen: OrderedDict = OrderedDict()           # value -> last time, oldest first

    def add(self, value, ts: float, window: float) -> int:
        self.seen[value] = ts
        self.seen.move_to_end(value)
        while self.seen and ts - next(iter(self.seen.values())) > window:
            self.seen.popitem(last=False)
        return len(self.seen)


class RuleEngine:
    """Each new connection is checked only against the rules it can affect, so an
    old login can't be reported again because of later, unrelated traffic."""

    def __init__(self, config: RuleConfig | None = None):
        self.cfg = config or RuleConfig()
        self.ports: dict[tuple, _Recent] = defaultdict(_Recent)     # (src, dst) -> ports
        self.hosts: dict[tuple, _Recent] = defaultdict(_Recent)     # (src, port) -> hosts
        self.logins: dict[tuple, deque] = defaultdict(deque)        # (src, dst, port) -> times
        self.last_fired: dict[tuple, float] = {}
        self._last_prune = 0.0

    def update(self, starts: list[dict]) -> list[dict]:
        """Add connection starts (FlowMeter.pop_started); return any new rule alerts."""
        alerts = []
        for f in sorted(starts, key=lambda x: x["timestamp"]):
            alerts += self._check(f["src_ip"], f["dst_ip"], int(f["dst_port"]), float(f["timestamp"]))
        return alerts

    def _check(self, src: str, dst: str, port: int, now: float) -> list[dict]:
        c, out, w = self.cfg, [], int(self.cfg.window)
        n = self.ports[(src, dst)].add(port, now, c.window)
        if n >= c.scan_ports:
            out += self._fire("port_scan", src, dst, None, now, "PortScan", "medium",
                              f"{src} contacted {n} different ports on {dst} within {w} s")
        n = self.hosts[(src, port)].add(dst, now, c.window)
        if n >= c.sweep_hosts:
            out += self._fire("host_sweep", src, "many hosts", port, now, "PortScan", "medium",
                              f"{src} contacted {n} different hosts on port {port} within {w} s")
        if port in AUTH_PORTS:
            q = self.logins[(src, dst, port)]
            q.append(now)
            while now - q[0] > max(c.window, c.slow_window):
                q.popleft()
            recent = sum(1 for t in q if now - t <= c.window) if len(q) < c.slow_bruteforce_conns else 0
            if len(q) >= c.slow_bruteforce_conns or recent >= c.bruteforce_conns:
                out += self._fire("brute_force", src, dst, port, now, "BruteForce", "high",
                                  f"{src} opened {len(q)} {AUTH_PORTS[port]} connections to {dst}:{port} "
                                  f"in {max(now - q[0], 1):.0f} s (password guessing?)")
        if now - self._last_prune > 60:
            self._prune(now)
        return out

    def _prune(self, now: float):
        """Forget quiet sources so memory stays bounded."""
        self._last_prune = now
        for table, window in ((self.ports, self.cfg.window), (self.hosts, self.cfg.window)):
            for k in [k for k, r in table.items() if now - next(reversed(r.seen.values())) > window]:
                del table[k]
        for k in [k for k, q in self.logins.items() if now - q[-1] > self.cfg.slow_window]:
            del self.logins[k]
        self.last_fired = {k: t for k, t in self.last_fired.items() if now - t < self.cfg.cooldown}

    def _fire(self, rule, src, dst, port, now, family, severity, text) -> list[dict]:
        key = (rule, src, dst, port)
        if now - self.last_fired.get(key, -1e18) < self.cfg.cooldown:
            return []
        self.last_fired[key] = now
        return [{
            "verdict": "rule", "rule": rule, "family": family, "severity": severity,
            "src_ip": src, "dst_ip": dst, "dst_port": port, "timestamp": now,
            "attack_probability": None, "anomaly_ratio": None, "data_issue": False, "explained": True,
            "reasons": [{"feature": rule, "text": text}],
        }]
