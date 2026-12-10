"""Live intrusion detection: capture packets -> flows -> detector + rules -> alerts.

    python scripts/live_capture.py --list                  # show network interfaces
    python scripts/live_capture.py --iface "Wi-Fi"         # capture live (needs Npcap)
    python scripts/live_capture.py --pcap traffic.pcap     # analyse a capture file

Two detectors run side by side:
  * the ML detector scores each finished flow (known attack / unknown anomaly)
  * cross-flow rules catch patterns no single flow shows (port scans, password
    guessing); see src/ids/rules.py

Alerts are printed, and everything is appended to data/live/:
  flows.csv       the features of every flow (used for calibration)
  results.jsonl   one verdict per flow, plus rule alerts (the dashboard's
                  "Live capture" mode reads this)

A flow is scored when it ends: on a FIN packet, or 120 s after it started (as in
the training data). Long-lived connections therefore show up with up to a
2-minute delay. Ctrl+C scores whatever is still open and exits.

Only capture traffic on networks you own or are allowed to monitor.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from ids.capture import LiveCapture  # noqa: E402
from ids.config import DATA_DIR  # noqa: E402
from ids.engine import DETECTOR_FILE, Detector  # noqa: E402
from ids.flowmeter import FlowMeter, load_scapy_layers, parse_packet  # noqa: E402
from ids.rules import RuleConfig, RuleEngine  # noqa: E402

LIVE_DIR = DATA_DIR / "live"
COLOR = {"attack": "\033[91m", "anomaly": "\033[93m", "rule": "\033[95m", "end": "\033[0m"}


def list_interfaces() -> None:
    from scapy.all import conf
    try:
        ifaces = conf.ifaces
    except Exception as e:  # Npcap missing
        sys.exit(f"Could not list interfaces ({e}). Is Npcap installed?")
    print(ifaces)


class Pipeline:
    """Scores batches of finished flows and writes/prints the results."""

    def __init__(self, det: Detector, budget: float, out_dir: Path, quiet: bool, rules: RuleEngine | None):
        self.det, self.budget, self.out_dir, self.quiet, self.rules = det, budget, out_dir, quiet, rules
        self.totals = {"flows": 0, "attack": 0, "anomaly": 0, "rule": 0}

    def process(self, flows: list[dict], started: list[dict] | None = None) -> None:
        """Score finished flows with the model; feed connection starts to the rules."""
        rule_alerts = self.rules.update(started) if (self.rules and started) else []
        if not flows and not rule_alerts:
            return
        now = pd.Timestamp.now().isoformat(timespec="seconds")
        raised = time.time()                       # when the alert was actually raised
        for r in rule_alerts:
            r["time"], r["raised_at"] = now, raised
        records = []
        if flows:
            df = pd.DataFrame(flows)
            res = self.det.detect(df, budget=self.budget, explain=True, max_explain=50)
            res["time"], res["raised_at"] = now, raised
            records = res.to_dict(orient="records")
            flows_file = self.out_dir / "flows.csv"
            df.to_csv(flows_file, mode="a", header=not flows_file.exists(), index=False)
        with open(self.out_dir / "results.jsonl", "a", encoding="utf-8") as fh:
            for rec in records + rule_alerts:
                if rec["verdict"] == "benign":
                    rec.pop("reasons", None)
                fh.write(json.dumps(rec, default=str) + "\n")

        for rec in records + rule_alerts:
            if rec["verdict"] != "benign":
                self.totals[rec["verdict"]] += 1
                if not self.quiet:
                    self._print(rec)
        self.totals["flows"] += len(records)

    def _print(self, a: dict) -> None:
        c = COLOR.get(a["verdict"], "")
        why = a["reasons"][0]["text"] if a.get("reasons") else "(explanation on demand)"
        where = f"{a.get('src_ip')}:{a.get('src_port', '')} -> {a.get('dst_ip')}:{a.get('dst_port')}"
        prob = f"  p={a['attack_probability']:.2f}" if a.get("attack_probability") is not None else ""
        print(f"{c}[{a['verdict'].upper():7s}] {a['family']:10s} {a['severity']:8s} {where}{prob}"
              f"{COLOR['end']}\n            {why}")

    def summary(self, meter: FlowMeter) -> str:
        t = self.totals
        return (f"{meter.packets:,} packets -> {t['flows']:,} flows scored "
                f"({meter.dropped_single:,} single-packet flows ignored, {meter.skipped:,} non-TCP/UDP packets): "
                f"{t['attack']} known-attack alerts, {t['anomaly']} anomalies, {t['rule']} rule alerts. "
                f"Results in {self.out_dir}")


def run_pcap(args, pipe: Pipeline):
    from scapy.utils import PcapReader

    meter = FlowMeter()
    with PcapReader(args.pcap) as reader:
        for i, pkt in enumerate(reader, 1):
            meter.add(parse_packet(pkt))
            if i % 50_000 == 0:
                pipe.process(meter.pop_finished(), meter.pop_started())
    meter.flush()
    pipe.process(meter.pop_finished(), meter.pop_started())
    print("\n" + pipe.summary(meter))


def run_live(args, pipe: Pipeline):
    meter = FlowMeter()
    try:
        cap = LiveCapture(args.iface, meter, pipe.out_dir / "packets.pcap" if args.save_pcap else None)
        cap.start()
    except Exception as e:
        sys.exit(f"Could not start capture on {args.iface!r}: {e}\n"
                 "Check that Npcap is installed and the interface name is right (--list).")
    print(f"Capturing on {args.iface!r}, budget {pipe.budget:.2%}. Ctrl+C to stop.")
    last_status = started = time.time()
    try:
        while not args.duration or time.time() - started < args.duration:
            time.sleep(args.interval)
            if cap.error:
                print(f"Capture stopped: {cap.error}")
                break
            meter.expire(time.time())
            pipe.process(meter.pop_finished(), meter.pop_started())
            if time.time() - last_status > 30:
                t = pipe.totals
                print(f"  ... {meter.packets:,} packets, {len(meter.active):,} open flows, {t['flows']:,} scored, "
                      f"{t['attack']} attacks, {t['anomaly']} anomalies, {t['rule']} rule alerts, "
                      f"{cap.dropped():,} packets dropped")
                last_status = time.time()
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        lost = cap.stop()
        meter.flush()
        pipe.process(meter.pop_finished(), meter.pop_started())
        print(pipe.summary(meter))
        print(f"Packets dropped by the capture driver: {lost:,}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--iface", help='network interface, e.g. "Wi-Fi"')
    src.add_argument("--pcap", help="pcap/pcapng file to analyse instead of live traffic")
    src.add_argument("--list", action="store_true", help="list interfaces and exit")
    ap.add_argument("--model", default=str(DETECTOR_FILE), help="detector bundle (default: models/detector.joblib)")
    ap.add_argument("--budget", type=float, default=None, help="alarm budget, e.g. 0.001")
    ap.add_argument("--interval", type=float, default=3.0, help="seconds between scoring rounds")
    ap.add_argument("--out", default=str(LIVE_DIR), help="output folder")
    ap.add_argument("--quiet", action="store_true", help="don't print each alert")
    ap.add_argument("--duration", type=float, default=0, help="stop after this many seconds (0 = until Ctrl+C)")
    ap.add_argument("--save-pcap", action="store_true",
                    help="also save packet headers to <out>/packets.pcap (for the lab; needed to rebuild flows later)")
    ap.add_argument("--no-rules", action="store_true", help="ML detector only, no cross-flow rules")
    ap.add_argument("--scan-ports", type=int, default=RuleConfig.scan_ports,
                    help="distinct ports on one host within 60 s that count as a port scan")
    ap.add_argument("--bruteforce-conns", type=int, default=RuleConfig.bruteforce_conns,
                    help="logins to one service within 60 s that count as brute force")
    args = ap.parse_args()

    if args.list:
        list_interfaces()
        return
    load_scapy_layers()
    det = Detector(Path(args.model))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rules = None if args.no_rules else RuleEngine(RuleConfig(scan_ports=args.scan_ports,
                                                            bruteforce_conns=args.bruteforce_conns))
    pipe = Pipeline(det, det.budget(args.budget).rate, out_dir, args.quiet, rules)
    print(f"Detector {det.version}: {len(det.features)} features, {det.trained_on}"
          f"{'' if rules else ' (rules off)'}")
    run_pcap(args, pipe) if args.pcap else run_live(args, pipe)


if __name__ == "__main__":
    main()
