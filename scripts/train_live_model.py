"""Train the "live-safe" models: robust features minus LIVE_UNRELIABLE.

These are the features our own flow meter computes exactly as CIC-IDS2017's
CICFlowMeter defined them, so the model sees the same kind of numbers live
as it did in training. Compares against the robust (66-feature) model on the
same test set, then saves:

  models/binary_lightgbm_live.joblib, models/family_lightgbm_live.joblib,
  models/anomaly_autoencoder_live.joblib

    python scripts/train_live_model.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ids.anomaly import AutoencoderDetector  # noqa: E402
from ids.config import (  # noqa: E402
    CLEAN_FILE, ENV_FEATURES, FAMILY_ORDER, LABEL_COL, LIVE_UNRELIABLE, MODELS_DIR, REPORTS_DIR,
)
from ids.data import feature_columns  # noqa: E402
from ids.evaluate import binary_metrics, detection_by_attack, multiclass_metrics, threshold_for_fpr  # noqa: E402
from ids.models import fit_lgbm  # noqa: E402
from ids.split import load_splits  # noqa: E402

OUT = REPORTS_DIR / "stage4"
TARGET_FPR = 0.001


def evaluate(parts, feats, binary, family) -> tuple[dict, pd.Series]:
    val, test = parts["val"], parts["test"]
    thr = threshold_for_fpr(val["IsAttack"].to_numpy(), binary.predict_proba(val[feats])[:, 1], TARGET_FPR)
    s = binary.predict_proba(test[feats])[:, 1]
    b = binary_metrics(test["IsAttack"].to_numpy(), s, thr)
    f, _ = multiclass_metrics(test["Family"].astype(str), family.predict(test[feats]), FAMILY_ORDER)
    det = detection_by_attack(test[LABEL_COL], (s >= thr).astype(int))
    return {"attacks_caught": b["recall"], "missed": b["missed_attacks"],
            "false_alarms_per_day": b["false_alarms_per_day"], "pr_auc": b["pr_auc"],
            "family_macro_f1": f["macro_f1"]}, det


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(CLEAN_FILE)
    df["split"] = load_splits(df)
    parts = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    robust = [f for f in feature_columns(df.drop(columns="split")) if f not in ENV_FEATURES]
    live = [f for f in robust if f not in LIVE_UNRELIABLE]
    print(f"robust: {len(robust)} features, live-safe: {len(live)} features")

    tr, va = parts["train"], parts["val"]
    t = time.perf_counter()
    binary = fit_lgbm("binary", tr[live], tr["IsAttack"], va[live], va["IsAttack"])
    print(f"binary trained ({time.perf_counter() - t:.0f}s)")
    t = time.perf_counter()
    family = fit_lgbm("family", tr[live], tr["Family"].astype(str), va[live], va["Family"].astype(str))
    print(f"family trained ({time.perf_counter() - t:.0f}s)")
    t = time.perf_counter()
    benign = tr[tr["IsAttack"] == 0].sample(n=300_000, random_state=0)
    ae = AutoencoderDetector().fit(benign[live])
    print(f"autoencoder trained ({time.perf_counter() - t:.0f}s)")

    live_res, live_det = evaluate(parts, live, binary, family)
    rb = joblib.load(MODELS_DIR / "binary_lightgbm_robust.joblib")["model"]
    rf = joblib.load(MODELS_DIR / "family_lightgbm_robust.joblib")["model"]
    rob_res, rob_det = evaluate(parts, robust, rb, rf)

    table = pd.DataFrame({"robust (66)": rob_res, "live-safe (54)": live_res})
    print(table.round(4).to_string())
    det = pd.DataFrame({"robust (66)": rob_det, "live-safe (54)": live_det}).round(4)
    print(det.to_string())
    table.to_csv(OUT / "live_vs_robust.csv")
    det.to_csv(OUT / "live_vs_robust_by_attack.csv")
    (OUT / "live_vs_robust.json").write_text(json.dumps(
        {"robust": rob_res, "live": live_res, "removed": LIVE_UNRELIABLE}, indent=2, default=float))

    for name, obj in (("binary_lightgbm_live", {"model": binary, "features": live, "classes": list(binary.classes_)}),
                      ("family_lightgbm_live", {"model": family, "features": live, "classes": list(family.classes_)}),
                      ("anomaly_autoencoder_live", {"model": ae, "features": live})):
        joblib.dump(obj, MODELS_DIR / f"{name}.joblib", compress=3)
    print("Saved live-safe models in", MODELS_DIR)


if __name__ == "__main__":
    main()
