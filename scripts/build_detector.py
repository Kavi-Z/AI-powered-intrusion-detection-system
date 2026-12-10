"""Stage 4: package the deployable detector into ONE file, models/detector.joblib.

What goes in:
  * robust LightGBM attack/benign model    (known attacks)
  * robust LightGBM family model           (which attack)
  * autoencoder trained on benign traffic  (unknown anomalies)
  * thresholds for several alarm budgets, set on the VALIDATION set. Budget B
    gives each detector B/2, so together they stay near B (the Stage 3 hybrid).
  * expected performance per budget, measured on the TEST set
  * typical benign values per feature, so alerts can say "normal is ~X"

Also writes data/processed/replay_sample.parquet: test flows (never trained
on) used by the dashboard's replay mode.

    python scripts/build_detector.py                  # live-safe model (default, 54 features)
    python scripts/build_detector.py --variant robust # 66-feature model (CSV/offline use only)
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

from ids.config import CLEAN_FILE, LABEL_COL, MODELS_DIR, PROCESSED_DIR  # noqa: E402
from ids.data import feature_columns  # noqa: E402
from ids.evaluate import BENIGN_FLOWS_PER_DAY, threshold_for_fpr  # noqa: E402
from ids.split import load_splits  # noqa: E402

BUDGETS = [0.0005, 0.001, 0.002, 0.005, 0.01]
DEFAULT_BUDGET = 0.001
REPLAY_FILE = PROCESSED_DIR / "replay_sample.parquet"
REPLAY_ROWS = 40_000


VARIANTS = {
    "live": ("binary_lightgbm_live", "family_lightgbm_live", "anomaly_autoencoder_live",
             "CIC-IDS2017, live-safe features (no TCP-config, flag or header-length features)"),
    "robust": ("binary_lightgbm_robust", "family_lightgbm_robust", "anomaly_autoencoder",
               "CIC-IDS2017, robust features (no TCP-config features)"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS), default="live")
    ap.add_argument("--out", default=str(MODELS_DIR / "detector.joblib"))
    args = ap.parse_args()
    b_name, f_name, a_name, trained_on = VARIANTS[args.variant]
    binary = joblib.load(MODELS_DIR / f"{b_name}.joblib")
    family = joblib.load(MODELS_DIR / f"{f_name}.joblib")
    ae = joblib.load(MODELS_DIR / f"{a_name}.joblib")
    feats = binary["features"]
    assert family["features"] == feats and ae["features"] == feats, "models use different features"

    df = pd.read_parquet(CLEAN_FILE)
    df["split"] = load_splits(df)
    val, test = df[df["split"] == "val"], df[df["split"] == "test"]
    val_b = val[val["IsAttack"] == 0]

    print("Scoring validation and test sets...")
    clf_val = binary["model"].predict_proba(val_b[feats])[:, 1]
    ae_val = ae["model"].score(val_b[feats])
    clf_test = binary["model"].predict_proba(test[feats])[:, 1]
    ae_test = ae["model"].score(test[feats])
    y_test, fam_test = test["IsAttack"].to_numpy(), test["Family"].astype(str).to_numpy()

    zeros = np.zeros(len(val_b))
    budgets = {}
    for b in BUDGETS:
        t_clf = threshold_for_fpr(zeros, clf_val, b / 2)
        t_ae = threshold_for_fpr(zeros, ae_val, b / 2)
        alert = (clf_test >= t_clf) | (ae_test >= t_ae)
        fpr = float(alert[y_test == 0].mean())
        per_family = {f: float(alert[fam_test == f].mean()) for f in sorted(set(fam_test)) if f != "Benign"}
        budgets[b] = {
            "clf_threshold": t_clf, "ae_threshold": t_ae,
            "test_false_alarm_rate": fpr,
            "test_false_alarms_per_day": fpr * BENIGN_FLOWS_PER_DAY,
            "test_detection_rate": float(alert[y_test == 1].mean()),
            "test_detection_by_family": per_family,
        }
        print(f"  budget {b:.2%}: detection={budgets[b]['test_detection_rate']:.4f} "
              f"false alarms/day={budgets[b]['test_false_alarms_per_day']:.0f}")

    train_b = df[(df["split"] == "train") & (df["IsAttack"] == 0)][feats]
    bundle = {
        "version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M"),
        "features": feats,
        "binary": binary["model"],
        "family": family["model"],
        "family_classes": list(family["model"].classes_),
        "autoencoder": ae["model"],
        "budgets": budgets,
        "default_budget": DEFAULT_BUDGET,
        "benign_median": train_b.median().to_dict(),
        "benign_p99": train_b.quantile(0.99).to_dict(),
        "trained_on": trained_on,
        "variant": args.variant,
    }
    joblib.dump(bundle, args.out, compress=3)
    print(f"Saved {args.out}")

    # Replay sample: a realistic random slice of the test set, plus every
    # flow of the rarest attack types so the demo shows all families.
    rng = np.random.default_rng(0)
    base = test.sample(n=min(REPLAY_ROWS, len(test)), random_state=0)
    rare_labels = test[LABEL_COL].value_counts()
    rare = test[test[LABEL_COL].isin(rare_labels[rare_labels < 400].index)]
    replay = pd.concat([base, rare]).drop_duplicates()
    replay = replay.iloc[rng.permutation(len(replay))]
    cols = feature_columns(df.drop(columns="split")) + [LABEL_COL, "Family", "IsAttack"]
    replay[cols].reset_index(drop=True).to_parquet(REPLAY_FILE, index=False)
    print(f"Saved {REPLAY_FILE} ({len(replay):,} flows, {replay['IsAttack'].mean():.1%} attacks)")


if __name__ == "__main__":
    main()
