"""Calibrate the alarm budget on YOUR network's normal traffic.

Every network is different from the 2017 lab. A home network full of
streaming and gaming, or an office full of video calls, may trip the lab-tuned
thresholds more often than 0.1%. This script measures that and adjusts.

Steps:
 1. Capture a few hours of traffic you believe is clean (no attacks, no scans):
        python scripts/live_capture.py --iface "Wi-Fi" --quiet
    (flows are saved to data/live/flows.csv)
 2. Run:
        python scripts/calibrate_live.py
    It reports how often each budget would alarm on your traffic, and writes
    models/detector_local.joblib with thresholds raised where needed so that
    each budget's false-alarm rate on your traffic stays within the budget.
    Thresholds are only ever RAISED, never lowered below the lab-tested values.
 3. Use it:
        python scripts/live_capture.py --iface "Wi-Fi" --model models/detector_local.joblib

Calibrating on traffic that contains an attack would teach the detector to
ignore it, so only use a capture you trust.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ids.config import DATA_DIR, MODELS_DIR  # noqa: E402
from ids.engine import DETECTOR_FILE  # noqa: E402
from ids.evaluate import threshold_for_fpr  # noqa: E402
from ids.features import to_model_columns  # noqa: E402

MIN_FLOWS = 2_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flows", default=str(DATA_DIR / "live" / "flows.csv"))
    ap.add_argument("--model", default=str(DETECTOR_FILE))
    ap.add_argument("--out", default=str(MODELS_DIR / "detector_local.joblib"))
    args = ap.parse_args()

    flows = pd.read_csv(args.flows, low_memory=False)
    if len(flows) < MIN_FLOWS:
        sys.exit(f"Only {len(flows):,} flows in {args.flows}; capture at least {MIN_FLOWS:,} "
                 "(ideally 20,000+, a few hours of normal use) before calibrating.")
    bundle = joblib.load(args.model)
    X, _, _ = to_model_columns(flows, bundle["features"])
    clf = bundle["binary"].predict_proba(X)[:, 1]
    ae = bundle["autoencoder"].score(X)
    zeros = np.zeros(len(X))

    rows, new_budgets = [], {}
    for rate, b in sorted(bundle["budgets"].items()):
        before = float(((clf >= b["clf_threshold"]) | (ae >= b["ae_threshold"])).mean())
        t_clf = max(b["clf_threshold"], threshold_for_fpr(zeros, clf, rate / 2))
        t_ae = max(b["ae_threshold"], threshold_for_fpr(zeros, ae, rate / 2))
        after = float(((clf >= t_clf) | (ae >= t_ae)).mean())
        new_budgets[rate] = {**b, "clf_threshold": t_clf, "ae_threshold": t_ae,
                             "local_false_alarm_rate_before": before, "local_false_alarm_rate": after}
        rows.append({"budget": f"{rate:.2%}", "your alert rate (lab thresholds)": f"{before:.3%}",
                     "after calibration": f"{after:.3%}",
                     "classifier threshold": f"{b['clf_threshold']:.4f} -> {t_clf:.4f}",
                     "autoencoder threshold": f"{b['ae_threshold']:.3f} -> {t_ae:.3f}"})

    print(f"Calibrating on {len(flows):,} flows from {args.flows}\n")
    print(pd.DataFrame(rows).to_string(index=False))
    bundle["budgets"] = new_budgets
    bundle["calibrated_on"] = {"flows": len(flows), "file": str(args.flows),
                               "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    bundle["trained_on"] += f" | calibrated on {len(flows):,} local flows"
    joblib.dump(bundle, args.out, compress=3)
    print(f"\nSaved {args.out}. The 'known attacks caught' figures still come from the lab test set.")


if __name__ == "__main__":
    main()
