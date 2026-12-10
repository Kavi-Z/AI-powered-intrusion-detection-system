"""Stage 2: honest baselines for two tasks.

  binary : is this flow an attack?            (target: IsAttack)
  family : which attack family is it?         (target: Family, 8 classes)

Models, from "no skill" to strong:
  majority       always predicts the most common class (the floor to beat)
  logreg         logistic regression on log-scaled features
  random_forest  sklearn random forest
  lightgbm       gradient-boosted trees, early-stopped on the validation set

Rules that keep the numbers honest:
  * one fixed split (src/ids/split.py); thresholds and model choice use the
    validation set only, and the test set is touched once for the final report
  * the binary detector is reported at two operating points:
      default   probability >= 0.5
      fpr_0.1%  threshold set on validation so <= 0.1% of benign flows alarm
  * class imbalance is handled with square-root balanced weights: rare
    classes count more, but an 11-row class can't dominate training

    python scripts/train_baselines.py                 # full run
    python scripts/train_baselines.py --sample 0.05   # quick smoke test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer, StandardScaler  # noqa: E402

from ids.config import CLEAN_FILE, LABEL_COL, MODELS_DIR, REPORTS_DIR  # noqa: E402
from ids.data import feature_columns  # noqa: E402
from ids.evaluate import (  # noqa: E402
    binary_metrics,
    detection_by_attack,
    multiclass_metrics,
    plot_confusion,
    plot_recall_table,
    threshold_for_fpr,
)
from ids.split import load_splits  # noqa: E402

OUT = REPORTS_DIR / "stage2"
SEED = 42
TARGET_FPR = 0.001  # 0.1% of benign flows -> about 370 false alarms per day
FAMILY_ORDER = ["Benign", "DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot", "Rare"]
LOGREG_MAX_ROWS = 300_000  # logistic regression gets slow and gains nothing beyond this


def sqrt_balanced_weights(y: pd.Series) -> np.ndarray:
    counts = y.value_counts()
    w = np.sqrt(len(y) / (len(counts) * counts))
    return y.map(w).to_numpy(dtype=np.float32)


def stratified_subsample(X, y, max_rows, seed=SEED):
    if len(X) <= max_rows:
        return X, y
    frac = max_rows / len(X)
    # keep every row of tiny classes, sample the big ones
    idx = (
        y.groupby(y, observed=True, group_keys=False)
        .apply(lambda s: s if len(s) < 1000 else s.sample(frac=frac, random_state=seed))
        .index
    )
    return X.loc[idx], y.loc[idx]


def build_models(task: str) -> dict:
    objective = "binary" if task == "binary" else "multiclass"
    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "logreg": make_pipeline(
            FunctionTransformer(np.log1p),  # features are >= 0 and heavy-tailed
            StandardScaler(),
            LogisticRegression(max_iter=2000),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100, min_samples_leaf=2, max_samples=0.3,
            n_jobs=-1, random_state=SEED,
        ),
        "lightgbm": lgb.LGBMClassifier(
            objective=objective, n_estimators=2000, learning_rate=0.05, num_leaves=63,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            n_jobs=-1, random_state=SEED, verbose=-1,
        ),
    }


def fit(name, model, X_tr, y_tr, X_val, y_val):
    w = sqrt_balanced_weights(y_tr)
    if name == "majority":
        model.fit(X_tr, y_tr)
    elif name == "logreg":
        Xs, ys = stratified_subsample(X_tr, y_tr, LOGREG_MAX_ROWS)
        model.fit(Xs, ys, logisticregression__sample_weight=sqrt_balanced_weights(ys))
    elif name == "lightgbm":
        model.fit(
            X_tr, y_tr, sample_weight=w, eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
    else:
        model.fit(X_tr, y_tr, sample_weight=w)
    return model


def timed_predict_proba(model, X):
    t = time.perf_counter()
    p = model.predict_proba(X)
    return p, (time.perf_counter() - t) / len(X) * 1e6  # microseconds per flow


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=float, default=1.0, help="fraction of rows (smoke test)")
    ap.add_argument("--models", nargs="+", default=["majority", "logreg", "random_forest", "lightgbm"])
    ap.add_argument("--tasks", nargs="+", default=["binary", "family"])
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    df = pd.read_parquet(CLEAN_FILE)
    df["split"] = load_splits(df)
    if args.sample < 1:
        keep = df[LABEL_COL].groupby(df[LABEL_COL], observed=True, group_keys=False).apply(
            lambda s: s if len(s) < 200 else s.sample(frac=args.sample, random_state=SEED)
        ).index
        df = df.loc[keep]
        print(f"SMOKE TEST on {len(df):,} rows")
    feats = feature_columns(df.drop(columns="split"))
    parts = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    X = {s: p[feats] for s, p in parts.items()}
    print({s: f"{len(p):,}" for s, p in parts.items()}, f"| {len(feats)} features")

    summary = {"n_rows": {s: len(p) for s, p in parts.items()}, "features": feats}

    # ------------------------------------------------------------------ binary
    if "binary" in args.tasks:
        y = {s: p["IsAttack"] for s, p in parts.items()}
        rows, detect = [], {}
        for name, model in build_models("binary").items():
            if name not in args.models:
                continue
            t0 = time.perf_counter()
            fit(name, model, X["train"], y["train"], X["val"], y["val"])
            train_s = time.perf_counter() - t0

            val_scores = model.predict_proba(X["val"])[:, 1]
            test_scores, us_per_flow = timed_predict_proba(model, X["test"])
            test_scores = test_scores[:, 1]

            thr = threshold_for_fpr(y["val"].to_numpy(), val_scores, TARGET_FPR)
            for op, t in (("default", 0.5), ("fpr_0.1%", thr)):
                m = binary_metrics(y["test"].to_numpy(), test_scores, t)
                rows.append({"model": name, "operating_point": op, **m,
                             "train_seconds": train_s, "us_per_flow": us_per_flow})
            detect[name] = detection_by_attack(parts["test"][LABEL_COL], (test_scores >= thr).astype(int))
            joblib.dump({"model": model, "threshold": thr, "features": feats},
                        MODELS_DIR / f"binary_{name}.joblib", compress=3)
            r = rows[-1]
            print(f"[binary] {name:14s} recall={r['recall']:.4f} precision={r['precision']:.4f} "
                  f"false_alarms/day={r['false_alarms_per_day']:.0f} train={train_s:.0f}s")

        res = pd.DataFrame(rows)
        res.to_csv(OUT / "binary_results.csv", index=False)
        det = pd.DataFrame(detect)
        det = det.loc[["Benign"] + sorted(i for i in det.index if i != "Benign")]
        det.to_csv(OUT / "binary_detection_by_attack.csv")
        plot_recall_table(
            det.rename(index={"Benign": "Benign (= false-alarm rate)"}),
            "Share of flows flagged as attack, test set\n(threshold set for 0.1% false alarms)",
            OUT / "binary_detection_by_attack.png",
        )
        summary["binary"] = res.to_dict(orient="records")

    # ------------------------------------------------------------------ family
    if "family" in args.tasks:
        y = {s: p["Family"].astype(str) for s, p in parts.items()}
        rows, recalls, best = [], {}, (None, -1.0)
        for name, model in build_models("family").items():
            if name not in args.models:
                continue
            t0 = time.perf_counter()
            fit(name, model, X["train"], y["train"], X["val"], y["val"])
            train_s = time.perf_counter() - t0

            val_macro = multiclass_metrics(y["val"], model.predict(X["val"]), FAMILY_ORDER)[0]["macro_f1"]
            proba, us_per_flow = timed_predict_proba(model, X["test"])
            pred = np.asarray(model.classes_)[proba.argmax(1)]
            s, per_class = multiclass_metrics(y["test"], pred, FAMILY_ORDER)
            per_class.to_csv(OUT / f"family_per_class_{name}.csv")
            recalls[name] = per_class["recall"]
            rows.append({"model": name, "val_macro_f1": val_macro, **s,
                         "train_seconds": train_s, "us_per_flow": us_per_flow})
            joblib.dump({"model": model, "features": feats, "classes": list(model.classes_)},
                        MODELS_DIR / f"family_{name}.joblib", compress=3)
            if val_macro > best[1]:
                best = (name, val_macro, pred)
            print(f"[family] {name:14s} macro_f1={s['macro_f1']:.4f} min_recall={s['min_class_recall']:.3f} "
                  f"false_alarms/day={s['false_alarms_per_day']:.0f} train={train_s:.0f}s")

        res = pd.DataFrame(rows)
        res.to_csv(OUT / "family_results.csv", index=False)
        plot_recall_table(pd.DataFrame(recalls), "Recall per attack family, test set",
                          OUT / "family_recall.png")
        plot_confusion(y["test"], best[2], FAMILY_ORDER,
                       f"Confusion matrix, {best[0]} (best on validation), test set\nrows sum to 1",
                       OUT / "family_confusion.png")
        summary["family"] = res.to_dict(orient="records")
        summary["family_best_model"] = best[0]

        if "lightgbm" in args.models:
            lgbm = joblib.load(MODELS_DIR / "family_lightgbm.joblib")["model"]
            imp = pd.Series(lgbm.booster_.feature_importance("gain"), index=feats)
            (imp / imp.sum()).sort_values(ascending=False).rename("gain_share").to_csv(
                OUT / "feature_importance_lightgbm.csv")

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nReports in {OUT}")


if __name__ == "__main__":
    main()
