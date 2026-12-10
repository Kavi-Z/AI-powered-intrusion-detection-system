"""Score a lab verification run: which attacks were detected, by what, how fast.

    python scripts/score_lab.py                          # data/lab/attacks.csv + data/lab/results.jsonl
    python scripts/score_lab.py --victim 192.168.56.10

A flow belongs to a test if it started inside that test's time window and
involves the victim. Writes reports/lab/summary.md and per-test CSV files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_results(path: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    if "raised_at" in df:
        df["raised_at"] = pd.to_numeric(df["raised_at"], errors="coerce")
    return df


def markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--attacks", default=str(ROOT / "data/lab/attacks.csv"))
    ap.add_argument("--results", default=str(ROOT / "data/lab/results.jsonl"))
    ap.add_argument("--victim", default="192.168.56.10", help="lab VM address")
    ap.add_argument("--slack", type=float, default=2.0, help="seconds added to each side of a window")
    ap.add_argument("--out", default=str(ROOT / "reports/lab"))
    args = ap.parse_args()

    tests = pd.read_csv(args.attacks)
    res = load_results(Path(args.results))
    res = res[(res["src_ip"] == args.victim) | (res["dst_ip"] == args.victim)].copy()
    res["test"] = "outside tests"
    for t in tests.itertuples():
        inside = res["timestamp"].between(t.start - args.slack, t.end + args.slack)
        res.loc[inside, "test"] = t.name
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for t in tests.itertuples():
        r = res[res["test"] == t.name]
        flows = r[r["verdict"] != "rule"]
        alerts = r[r["verdict"] != "benign"]
        by = ", ".join(f"{k} {v}" for k, v in alerts["verdict"].value_counts().items()) or "-"
        fams = ", ".join(f"{k} {v}" for k, v in alerts["family"].value_counts().items()) or "-"
        # real detection delay: when the first alert was raised (older runs: when its flow began)
        when = alerts["raised_at"] if "raised_at" in alerts and alerts["raised_at"].notna().any() else alerts["timestamp"]
        delay = when.min() - t.start if len(alerts) else None
        if t.expected == "Benign":
            outcome = "PASS (no alerts)" if alerts.empty else f"{len(alerts)} false alarms"
        else:
            outcome = "DETECTED" if len(alerts) else "MISSED"
            if len(alerts) and t.expected not in set(alerts["family"]):
                outcome += " (other family)"
        rows.append({
            "test": t.name, "expected": t.expected, "outcome": outcome, "flows": len(flows),
            "flows alerted": int((flows["verdict"] != "benign").sum()),
            "share alerted": f"{(flows['verdict'] != 'benign').mean():.1%}" if len(flows) else "-",
            "alerts by": by, "families": fams,
            "detected after (s)": f"{max(delay, 0):.0f}" if delay is not None else "-",
        })
        alerts.to_csv(out / f"{t.name}_alerts.csv", index=False)

    rest = res[res["test"] == "outside tests"]
    rest_flows = rest[rest["verdict"] != "rule"]
    table = pd.DataFrame(rows)
    fa = int((rest["verdict"] != "benign").sum())
    lines = [
        "# Lab verification results", "",
        f"Victim {args.victim}; {len(res):,} flows/alerts involving it.", "",
        markdown(table), "",
        f"Outside the test windows: {len(rest_flows):,} flows, {fa} alerts (false alarms).", "",
        "Detected = at least one alert during the test. 'Detected after' = seconds from the test's start "
        "until the first alert was raised. 'Share alerted' is the per-flow view: "
        "rules raise one alert per attack, the ML model one per flow.",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(table.to_string(index=False))
    print(f"\nOutside test windows: {len(rest_flows):,} flows, {fa} false alarms.")
    print(f"Report: {out / 'summary.md'}")


if __name__ == "__main__":
    main()
