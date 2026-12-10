"""Stage 3b: can the system catch attacks it has never seen?

Leave-one-family-out. For each attack family F:
  * classifier : LightGBM (robust features) trained WITHOUT F in train or
                 validation, so F is genuinely new to it
  * isoforest  : Isolation Forest trained on benign traffic only
  * autoencoder: autoencoder trained on benign traffic only
  * hybrid     : alert if classifier OR autoencoder fires, each at half the
                 false-alarm budget, so the total stays ~0.1%
Detection rate on F uses ALL rows of F (none were used for training), and
the false-alarm rate uses the benign test rows.

The "known" column is the reference: the classifier when F *was* in training.

    python scripts/unseen_attacks.py                 # full run (~20 min)
    python scripts/unseen_attacks.py --sample 0.05   # quick smoke test
    python scripts/unseen_attacks.py --fpr 0.01      # looser 1% false-alarm budget
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ids.anomaly import AutoencoderDetector, IsoForestDetector  # noqa: E402
from ids.config import CLEAN_FILE, ENV_FEATURES, FAMILY_ORDER, LABEL_COL, MODELS_DIR, REPORTS_DIR  # noqa: E402
from ids.data import feature_columns  # noqa: E402
from ids.evaluate import BENIGN_FLOWS_PER_DAY, plot_recall_table, threshold_for_fpr  # noqa: E402
from ids.models import fit_lgbm  # noqa: E402
from ids.split import load_splits  # noqa: E402

OUT_ROOT = REPORTS_DIR / "stage3" / "unseen"
ANOMALY_TRAIN_ROWS = 300_000  # benign rows used to fit the anomaly detectors
ATTACK_FAMILIES = [f for f in FAMILY_ORDER if f != "Benign"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=float, default=1.0)
    ap.add_argument("--fpr", type=float, default=0.001, help="false-alarm budget on benign flows")
    args = ap.parse_args()
    TARGET_FPR = args.fpr
    save_models = args.fpr == 0.001 and args.sample == 1
    OUT = OUT_ROOT / f"fpr_{args.fpr:g}"
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(CLEAN_FILE)
    df["split"] = load_splits(df)
    if args.sample < 1:
        keep = df.groupby(LABEL_COL, observed=True, group_keys=False)[LABEL_COL].apply(
            lambda s: s if len(s) < 200 else s.sample(frac=args.sample, random_state=0)).index
        df = df.loc[keep]
        print(f"SMOKE TEST on {len(df):,} rows")
    feats = [f for f in feature_columns(df.drop(columns="split")) if f not in ENV_FEATURES]
    fam = df["Family"].astype(str)

    is_tr, is_val, is_te = (df["split"] == s for s in ("train", "val", "test"))
    benign = fam == "Benign"
    val_b, test_b = df[is_val & benign], df[is_te & benign]

    def fpr(scores_test_benign, thr):
        return float(np.mean(scores_test_benign >= thr))

    # ---- anomaly detectors (trained once, benign only) ----------------------
    tr_b = df[is_tr & benign]
    tr_b = tr_b.sample(n=min(ANOMALY_TRAIN_ROWS, len(tr_b)), random_state=0)
    anomaly = {}
    for name, det in (("isoforest", IsoForestDetector()), ("autoencoder", AutoencoderDetector())):
        t = time.perf_counter()
        det.fit(tr_b[feats])
        val_s = det.score(val_b[feats])
        thr = threshold_for_fpr(np.zeros(len(val_s)), val_s, TARGET_FPR)
        thr_half = threshold_for_fpr(np.zeros(len(val_s)), val_s, TARGET_FPR / 2)
        attack_rows = df[~benign]
        anomaly[name] = {
            "det": det, "thr": thr, "thr_half": thr_half,
            "test_benign": det.score(test_b[feats]),
            "attack": pd.Series(det.score(attack_rows[feats]), index=attack_rows.index),
        }
        if save_models:
            joblib.dump({"model": det, "threshold": thr, "threshold_half_budget": thr_half,
                         "features": feats}, MODELS_DIR / f"anomaly_{name}.joblib", compress=3)
        print(f"[{name}] fitted on {len(tr_b):,} benign flows, test FPR="
              f"{fpr(anomaly[name]['test_benign'], thr):.4%} ({time.perf_counter() - t:.0f}s)")

    # ---- reference classifier: all families known ----------------------------
    t = time.perf_counter()
    ref = fit_lgbm("binary", df.loc[is_tr, feats], df.loc[is_tr, "IsAttack"],
                   df.loc[is_val, feats], df.loc[is_val, "IsAttack"])
    ref_thr = threshold_for_fpr(np.zeros(len(val_b)), ref.predict_proba(val_b[feats])[:, 1], TARGET_FPR)
    print(f"[reference classifier] trained ({time.perf_counter() - t:.0f}s)")

    # ---- leave one family out ------------------------------------------------
    rows = []
    ae = anomaly["autoencoder"]
    for F in ATTACK_FAMILIES:
        t = time.perf_counter()
        is_F = fam == F
        if is_F.sum() == 0:
            continue
        tr, va = is_tr & ~is_F, is_val & ~is_F
        clf = fit_lgbm("binary", df.loc[tr, feats], df.loc[tr, "IsAttack"],
                       df.loc[va, feats], df.loc[va, "IsAttack"])
        val_b_s = clf.predict_proba(val_b[feats])[:, 1]
        thr = threshold_for_fpr(np.zeros(len(val_b_s)), val_b_s, TARGET_FPR)
        thr_half = threshold_for_fpr(np.zeros(len(val_b_s)), val_b_s, TARGET_FPR / 2)

        X_F = df.loc[is_F, feats]
        clf_F = clf.predict_proba(X_F)[:, 1]
        clf_test_b = clf.predict_proba(test_b[feats])[:, 1]
        ae_F = ae["attack"].loc[X_F.index].to_numpy()
        ref_F = ref.predict_proba(df.loc[is_F & is_te, feats])[:, 1]

        row = {
            "family": F, "n_flows": int(is_F.sum()),
            "known (classifier trained on it)": float(np.mean(ref_F >= ref_thr)),
            "classifier (unseen)": float(np.mean(clf_F >= thr)),
            "isoforest": float(np.mean(anomaly["isoforest"]["attack"].loc[X_F.index] >= anomaly["isoforest"]["thr"])),
            "autoencoder": float(np.mean(ae_F >= ae["thr"])),
            "hybrid (classifier OR autoencoder)": float(np.mean((clf_F >= thr_half) | (ae_F >= ae["thr_half"]))),
            "hybrid_test_fpr": float(np.mean((clf_test_b >= thr_half) | (ae["test_benign"] >= ae["thr_half"]))),
            "classifier_test_fpr": fpr(clf_test_b, thr),
        }
        rows.append(row)
        print(f"[unseen {F:10s}] n={row['n_flows']:>7,}  classifier={row['classifier (unseen)']:.3f}  "
              f"isoforest={row['isoforest']:.3f}  autoencoder={row['autoencoder']:.3f}  "
              f"hybrid={row['hybrid (classifier OR autoencoder)']:.3f}  ({time.perf_counter() - t:.0f}s)")

    res = pd.DataFrame(rows).set_index("family")
    res.to_csv(OUT / "leave_one_family_out.csv")

    cols = ["known (classifier trained on it)", "classifier (unseen)", "isoforest", "autoencoder",
            "hybrid (classifier OR autoencoder)"]
    table = res[cols].copy()
    fprs = {
        cols[0]: fpr(ref.predict_proba(test_b[feats])[:, 1], ref_thr),
        cols[1]: res["classifier_test_fpr"].mean(),
        cols[2]: fpr(anomaly["isoforest"]["test_benign"], anomaly["isoforest"]["thr"]),
        cols[3]: fpr(ae["test_benign"], ae["thr"]),
        cols[4]: res["hybrid_test_fpr"].mean(),
    }
    table.loc["Benign (= false-alarm rate)"] = pd.Series(fprs)
    table = table.loc[["Benign (= false-alarm rate)"] + [f for f in ATTACK_FAMILIES if f in table.index]]
    table.columns = ["known\n(trained on it)", "classifier\n(unseen)", "isolation\nforest",
                     "auto-\nencoder", "hybrid\n(clf OR AE)"]
    plot_recall_table(table, "Share of each attack family detected when it was NOT in training\n"
                             f"({TARGET_FPR:.1%} false-alarm budget; 'known' = reference)",
                      OUT / "unseen_detection.png")

    summary = {
        "false_alarms_per_day": {k: round(v * BENIGN_FLOWS_PER_DAY, 1) for k, v in fprs.items()},
        "mean_unseen_detection": res[cols].mean().round(4).to_dict(),
        "per_family": res.round(4).reset_index().to_dict(orient="records"),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary["mean_unseen_detection"], indent=1))
    print(json.dumps(summary["false_alarms_per_day"], indent=1))
    print(f"\nReports in {OUT}")


if __name__ == "__main__":
    main()
