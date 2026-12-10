"""Retrain the detector with your own lab data added to CIC-IDS2017.

    python scripts/label_lab.py                 # first: label the lab runs
    python scripts/train_with_lab.py            # train, then score honestly on the test run(s)
    python scripts/train_with_lab.py --deploy   # also make it models/detector.joblib (old one kept)

Honesty rules built in:
  * Lab runs are split by RUN, never by flow. Runs collected with the "test"
    profile (or named with --test-runs) are never used for training, early
    stopping or thresholds. They use different tools and settings than the
    training runs, so a good score means the model generalises, not memorises.
  * Thresholds come from held-out normal traffic only: the CIC-IDS2017
    validation set (as before) and a held-out quarter of the lab's normal
    flows. The stricter threshold wins.
  * The new model is compared with the current one on the same test runs and on
    the CIC-IDS2017 test set, so you see whether lab data helped or hurt.

Writes models/detector_lab.joblib and reports/lab_training/summary.md.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ids.anomaly import AutoencoderDetector  # noqa: E402
from ids.config import CLEAN_FILE, FAMILY_ORDER, MODELS_DIR, REPORTS_DIR  # noqa: E402
from ids.engine import DETECTOR_FILE, Detector  # noqa: E402
from ids.evaluate import BENIGN_FLOWS_PER_DAY, multiclass_metrics, threshold_for_fpr  # noqa: E402
from ids.features import to_model_columns  # noqa: E402
from ids.lab import LAB_RUNS_DIR  # noqa: E402
from ids.models import make_lgbm, sqrt_balanced_weights  # noqa: E402
from ids.split import SPLIT_FILE  # noqa: E402

BUDGETS = [0.0005, 0.001, 0.002, 0.005, 0.01]
DEFAULT_BUDGET = 0.001
LAB_MAX_FPR = 0.01          # at most 1% of held-out lab normal flows may alert, at any budget
OUT = REPORTS_DIR / "lab_training"


def fit(task, X, y, w, Xv, yv, wv):
    model = make_lgbm(task)
    model.fit(X, y, sample_weight=w, eval_set=[(Xv, yv)], eval_sample_weight=[wv],
              callbacks=[lgb.early_stopping(50, verbose=False)])
    return model


def lab_scores(det: Detector, lab: pd.DataFrame) -> pd.DataFrame:
    """Per test of the held-out runs: how many flows alerted, was it noticed, was it named right."""
    res = det.detect(lab, explain=False)
    res["test"], res["expected"], res["run"] = lab["test"].values, lab["family"].values, lab["run"].values
    res["alert"] = res["verdict"] != "benign"
    rows = []
    for (run, test), g in res.groupby(["run", "test"], sort=False):
        exp = g["expected"].iloc[0]
        att = g[g["verdict"] == "attack"]
        rows.append({
            "run": run, "test": test, "expected": exp, "flows": len(g),
            "alerted": f"{g['alert'].mean():.1%}",
            "result": ("false alarms: %d" % g["alert"].sum() if g["alert"].any() else "clean")
                      if exp == "Benign" else ("noticed" if g["alert"].any() else "MISSED"),
            "named right": f"{(att['family'] == exp).mean():.0%}" if len(att) and exp != "Benign" else "-",
        })
    return pd.DataFrame(rows)


def markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labelled", default=str(LAB_RUNS_DIR / "labelled.parquet"))
    ap.add_argument("--test-runs", nargs="*", help="runs held out for testing (default: the 'test' profile runs)")
    ap.add_argument("--lab-weight", type=float, default=20.0,
                    help="how much one lab flow counts compared with one CIC-IDS2017 flow")
    ap.add_argument("--cap", type=int, default=3000, help="max flows per test per run (floods are huge)")
    ap.add_argument("--cic-sample", type=float, default=1.0, help="fraction of CIC-IDS2017 benign rows to use (speed)")
    ap.add_argument("--base", default=str(DETECTOR_FILE), help="current detector, for features and comparison")
    ap.add_argument("--out", default=str(MODELS_DIR / "detector_lab.joblib"))
    ap.add_argument("--deploy", action="store_true", help="also install as models/detector.joblib")
    args = ap.parse_args()
    t0 = time.perf_counter()
    rng = np.random.default_rng(0)

    # ------------------------------------------------------------ lab data
    lab = pd.read_parquet(args.labelled)
    test_runs = set(args.test_runs) if args.test_runs else set(lab.loc[lab["profile"] == "test", "run"])
    if not test_runs:
        sys.exit("No test run: collect one with `bash lab/collect.sh <name> test`, or name one with --test-runs.")
    unknown = test_runs - set(lab["run"])
    if unknown:
        sys.exit(f"Unknown test runs {sorted(unknown)}; runs available: {sorted(set(lab['run']))}")
    train_lab = lab[~lab["run"].isin(test_runs)]
    test_lab = lab[lab["run"].isin(test_runs)].reset_index(drop=True)
    if train_lab.empty:
        sys.exit("Every run is a test run; collect at least one 'train' run.")
    train_lab = train_lab.sample(frac=1, random_state=0)
    train_lab = train_lab[train_lab.groupby(["run", "test"]).cumcount() < args.cap]
    hold = train_lab.groupby("family").sample(frac=0.25, random_state=0)
    fit_lab = train_lab.drop(hold.index)
    print(f"Lab: training runs {sorted(set(train_lab['run']))}, test runs {sorted(test_runs)}")
    print(fit_lab.groupby("family").size().rename("lab flows for training").to_string())

    base = joblib.load(args.base)
    feats = base["features"]
    Xl_fit = to_model_columns(fit_lab, feats)[0]
    Xl_hold = to_model_columns(hold, feats)[0]

    # ------------------------------------------------------------ CIC-IDS2017
    cic = pd.read_parquet(CLEAN_FILE, columns=feats + ["Family", "IsAttack"])
    split = pd.read_parquet(SPLIT_FILE)["split"].to_numpy()
    assert len(split) == len(cic), "saved split doesn't match the data: rerun prepare_data.py"
    keep = (cic["IsAttack"].to_numpy() == 1) | (rng.random(len(cic)) < args.cic_sample)
    tr, va, te = (cic[(split == s) & keep] for s in ("train", "val", "test"))
    print(f"CIC-IDS2017: {len(tr):,} train, {len(va):,} validation, {len(te):,} test rows")

    def stack(cic_part, Xl, lab_part, target):
        X = pd.concat([cic_part[feats], Xl], ignore_index=True)
        if target == "binary":
            y = pd.concat([cic_part["IsAttack"].astype(int), lab_part["label"]], ignore_index=True)
        else:
            y = pd.concat([cic_part["Family"].astype(str), lab_part["family"].astype(str)], ignore_index=True)
        is_lab = np.r_[np.zeros(len(cic_part)), np.ones(len(lab_part))].astype(bool)
        w = sqrt_balanced_weights(y) * np.where(is_lab, args.lab_weight, 1.0)
        return X, y, w

    models = {}
    for task in ("binary", "family"):
        t = time.perf_counter()
        X, y, w = stack(tr, Xl_fit, fit_lab, task)
        Xv, yv, wv = stack(va, Xl_hold, hold, task)
        models[task] = fit(task, X, y, w, Xv, yv, wv)
        print(f"{task} model: {models[task].best_iteration_} trees ({time.perf_counter() - t:.0f} s)")

    t = time.perf_counter()
    cic_benign = tr[tr["IsAttack"] == 0].sample(n=min(300_000, int((tr["IsAttack"] == 0).sum())), random_state=0)
    lab_benign = Xl_fit[(fit_lab["family"] == "Benign").to_numpy()]
    reps = int(min(10, max(1, args.lab_weight // 2)))
    ae = AutoencoderDetector().fit(pd.concat([cic_benign[feats]] + [lab_benign] * reps, ignore_index=True))
    print(f"autoencoder: {len(cic_benign):,} CIC + {len(lab_benign):,}x{reps} lab normal flows "
          f"({time.perf_counter() - t:.0f} s)")

    # ------------------------------------------------------------ thresholds
    va_b = va[va["IsAttack"] == 0][feats]
    hold_b = Xl_hold[(hold["family"] == "Benign").to_numpy()]
    s_cic = models["binary"].predict_proba(va_b)[:, 1], ae.score(va_b)
    s_lab = (models["binary"].predict_proba(hold_b)[:, 1], ae.score(hold_b)) if len(hold_b) else None
    if len(hold_b) < 100:
        print(f"Warning: only {len(hold_b)} held-out lab normal flows; collect more normal traffic.")
    p_te, a_te = models["binary"].predict_proba(te[feats])[:, 1], ae.score(te[feats])
    y_te, f_te = te["IsAttack"].to_numpy(), te["Family"].astype(str).to_numpy()
    budgets = {}
    for b in BUDGETS:
        thr = []
        for i in (0, 1):
            t_c = threshold_for_fpr(np.zeros(len(va_b)), s_cic[i], b / 2)
            t_l = threshold_for_fpr(np.zeros(len(hold_b)), s_lab[i], max(b / 2, LAB_MAX_FPR)) if s_lab else 0.0
            thr.append(max(t_c, t_l))
        alert = (p_te >= thr[0]) | (a_te >= thr[1])
        fpr = float(alert[y_te == 0].mean())
        budgets[b] = {
            "clf_threshold": thr[0], "ae_threshold": thr[1],
            "test_false_alarm_rate": fpr, "test_false_alarms_per_day": fpr * BENIGN_FLOWS_PER_DAY,
            "test_detection_rate": float(alert[y_te == 1].mean()),
            "test_detection_by_family": {f: float(alert[f_te == f].mean()) for f in sorted(set(f_te)) if f != "Benign"},
        }

    bundle = {**base,
              "version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M") + "-lab",
              "binary": models["binary"], "family": models["family"],
              "family_classes": list(models["family"].classes_), "autoencoder": ae,
              "budgets": budgets, "default_budget": DEFAULT_BUDGET,
              "trained_on": base["trained_on"].split(" | ")[0] + f" + lab runs {sorted(set(train_lab['run']))}",
              "variant": "live+lab",
              "lab": {"train_runs": sorted(set(train_lab["run"])), "test_runs": sorted(test_runs),
                      "lab_weight": args.lab_weight, "cap": args.cap, "train_flows": len(fit_lab)}}
    bundle.pop("calibrated_on", None)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.out, compress=3)

    # ------------------------------------------------------------ compare old vs new
    old, new = Detector(Path(args.base)), Detector(Path(args.out))
    cic_rows = []
    for name, det, fam in (("current", old, base["family"]), ("with lab data", new, models["family"])):
        b = det.budget(DEFAULT_BUDGET)
        f1, _ = multiclass_metrics(f_te, fam.predict(te[feats]), FAMILY_ORDER)
        cic_rows.append({"model": name, "attacks caught": f"{b.expected_detection_rate:.2%}"
                         if name == "current" else f"{budgets[DEFAULT_BUDGET]['test_detection_rate']:.2%}",
                         "false alarms/day": f"{(base['budgets'][DEFAULT_BUDGET] if name == 'current' else budgets[DEFAULT_BUDGET])['test_false_alarms_per_day']:.0f}",
                         "family macro-F1": f"{f1['macro_f1']:.3f}"})
    cic_table = pd.DataFrame(cic_rows)
    if args.cic_sample < 1:
        print("Note: --cic-sample < 1, so CIC false alarms/day are on a sample and only indicative.")

    lab_old, lab_new = lab_scores(old, test_lab), lab_scores(new, test_lab)
    lab_table = lab_old[["run", "test", "expected", "flows"]].copy()
    for col in ("alerted", "result", "named right"):
        lab_table[f"{col} (current)"] = lab_old[col].values
        lab_table[f"{col} (lab model)"] = lab_new[col].values

    pd.set_option("display.width", 220)
    print("\nCIC-IDS2017 test set (0.1% budget):\n" + cic_table.to_string(index=False))
    print("\nHeld-out lab runs (never used for training):\n" + lab_table.to_string(index=False))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.md").write_text("\n".join([
        "# Retraining with lab data", "",
        f"Model `{bundle['version']}` · training runs {bundle['lab']['train_runs']} · "
        f"test runs {bundle['lab']['test_runs']} · lab weight {args.lab_weight} · cap {args.cap} flows per test", "",
        "## CIC-IDS2017 test set (0.1% budget)", "", markdown(cic_table), "",
        "## Held-out lab runs", "",
        "The test runs use different tools and settings than the training runs and were never "
        "used for training, early stopping or thresholds.", "", markdown(lab_table), "",
        "'alerted' = share of the test's flows that raised an ML alert; 'noticed' = at least one. "
        "Cross-flow rule alerts are not included here: this compares the models only.",
    ]), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(
        {"version": bundle["version"], "lab": bundle["lab"], "cic": cic_rows,
         "lab_test": lab_table.to_dict(orient="records")}, indent=2, default=str))
    print(f"\nSaved {args.out} and {OUT / 'summary.md'} ({time.perf_counter() - t0:.0f} s)")

    if args.deploy:
        backup = MODELS_DIR / f"detector_before_{bundle['version']}.joblib"
        shutil.copy2(DETECTOR_FILE, backup)
        shutil.copy2(args.out, DETECTOR_FILE)
        print(f"Installed as {DETECTOR_FILE} (previous one kept as {backup.name})")


if __name__ == "__main__":
    main()
