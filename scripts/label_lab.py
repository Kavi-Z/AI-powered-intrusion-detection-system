"""Label the flows of every lab run and show what each run contains.

    python scripts/label_lab.py                       # all runs in data/lab_runs/
    python scripts/label_lab.py --extra data/lab      # also an older run folder
    python scripts/label_lab.py --from-pcap           # rebuild flows from saved headers first

Writes data/lab_runs/labelled.parquet (used by train_with_lab.py).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from ids.lab import LAB_RUNS_DIR, VICTIM, find_runs, label_run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extra", nargs="*", default=[], help="other run folders (attacks.csv + flows.csv)")
    ap.add_argument("--victim", default=VICTIM)
    ap.add_argument("--from-pcap", action="store_true", help="rebuild flows from packets.pcap where saved")
    ap.add_argument("--out", default=str(LAB_RUNS_DIR / "labelled.parquet"))
    args = ap.parse_args()

    runs = find_runs(args.extra)
    if not runs:
        sys.exit(f"No runs found in {LAB_RUNS_DIR}. Collect one first (COLLECT_DATA.md).")
    parts = []
    for r in runs:
        df = label_run(r, args.victim, args.from_pcap)
        parts.append(df)
        lab = df[df["test"] != "background"]
        print(f"\n== {r.name} ({df['profile'].iloc[0]}): {len(lab):,} lab flows, "
              f"{(df['test'] == 'background').sum():,} background")
        print(lab.groupby(["test", "family"], sort=False).size().rename("flows").to_string())
    all_ = pd.concat(parts, ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    all_.to_parquet(args.out, index=False)
    print(f"\nSaved {len(all_):,} labelled flows from {len(runs)} runs to {args.out}")
    print(all_.groupby(["profile", "family"]).size().rename("flows").to_string())


if __name__ == "__main__":
    main()
