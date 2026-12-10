"""Stage 3a: is the model learning attacks, or shortcuts in the lab capture?

Three checks, all on the fixed Stage 2 split:

 1. SHAP: which features drive decisions, per attack family, and how much
    of the decision comes from ENV_FEATURES (TCP config, not behaviour).
 2. Ablation x seeds: LightGBM with all features vs the "robust" set
    (ENV_FEATURES removed), 3 random seeds each, mean +- std. If scores barely
    drop, the robust model is the one to deploy.
 3. Learning curve: how much training data the robust model needs. If 1% of
    the data is already enough, the dataset is easy and Stage 3b (unseen
    attacks) is the more meaningful test.

    python scripts/audit_features.py                 # full run (~20 min)
    python scripts/audit_features.py --sample 0.05   # quick smoke test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ids.config import (  # noqa: E402
    CLEAN_FILE, ENV_FEATURES, FAMILY_ORDER, LABEL_COL, MODELS_DIR, REPORTS_DIR,
)
from ids.data import feature_columns  # noqa: E402
from ids.evaluate import (  # noqa: E402
    TEXT, TEXT_2, binary_metrics, detection_by_attack, multiclass_metrics,
    plot_recall_table, threshold_for_fpr,
)
from ids.explain import global_importance  # noqa: E402
from ids.models import fit_lgbm  # noqa: E402
from ids.split import load_splits  # noqa: E402

OUT = REPORTS_DIR / "stage3" / "audit"
SEEDS = [42, 7, 2026]
TARGET_FPR = 0.001
SHAP_ROWS = 20_000
LEARNING_FRACS = [0.01, 0.05, 0.2, 0.5, 1.0]


def per_label_sample(df: pd.DataFrame, frac: float, seed: int) -> pd.DataFrame:
    """Sample a fraction of every label, keeping at least 1 row of each."""
    idx = []
    rng = np.random.default_rng(seed)
    for _, pos in df.groupby(LABEL_COL, observed=True).indices.items():
        n = max(1, int(round(frac * len(pos))))
        idx.append(rng.choice(pos, size=min(n, len(pos)), replace=False))
    return df.iloc[np.sort(np.concatenate(idx))]


def run_binary(parts, feats, seed, train=None):
    train = parts["train"] if train is None else train
    m = fit_lgbm("binary", train[feats], train["IsAttack"], parts["val"][feats], parts["val"]["IsAttack"], seed)
    val_s = m.predict_proba(parts["val"][feats])[:, 1]
    test_s = m.predict_proba(parts["test"][feats])[:, 1]
    thr = threshold_for_fpr(parts["val"]["IsAttack"].to_numpy(), val_s, TARGET_FPR)
    met = binary_metrics(parts["test"]["IsAttack"].to_numpy(), test_s, thr)
    det = detection_by_attack(parts["test"][LABEL_COL], (test_s >= thr).astype(int))
    return m, met, det


def run_family(parts, feats, seed):
    y = {s: p["Family"].astype(str) for s, p in parts.items()}
    m = fit_lgbm("family", parts["train"][feats], y["train"], parts["val"][feats], y["val"], seed)
    summary, per_class = multiclass_metrics(y["test"], m.predict(parts["test"][feats]), FAMILY_ORDER)
    return m, summary, per_class


def shap_section(parts, feats, out):
    """Explain the Stage 2 LightGBM models (all features)."""
    sample = per_label_sample(parts["test"], min(1.0, SHAP_ROWS / len(parts["test"])), 0)
    # make sure rare classes are represented: add every test row of small labels
    label_size = parts["test"].groupby(LABEL_COL, observed=True)[LABEL_COL].transform("size")
    small = parts["test"][label_size.to_numpy() < 500]
    sample = pd.concat([sample, small]).drop_duplicates()
    res = {}

    fam = joblib.load(MODELS_DIR / "family_lightgbm.joblib")["model"]
    imp = global_importance(fam, sample[feats])
    imp = imp[[c for c in FAMILY_ORDER if c in imp.columns]]
    share = imp / imp.sum()  # each class column sums to 1
    share.to_csv(out / "shap_family_share.csv")
    env_share = share.loc[[f for f in ENV_FEATURES if f in share.index]].sum()
    res["env_feature_shap_share_by_family"] = env_share.round(4).to_dict()

    top = share.max(axis=1).sort_values(ascending=False).head(15).index
    plot_recall_table(
        share.loc[top].round(3),
        "Share of each family's decision explained by a feature\n(mean |SHAP|, LightGBM, all features)",
        out / "shap_family_top15.png",
    )

    binm = joblib.load(MODELS_DIR / "binary_lightgbm.joblib")["model"]
    bimp = global_importance(binm, sample[feats])["mean_abs_shap"]
    bshare = (bimp / bimp.sum()).sort_values(ascending=False)
    bshare.rename("shap_share").to_csv(out / "shap_binary_share.csv")
    res["env_feature_shap_share_binary"] = round(float(bshare[[f for f in ENV_FEATURES if f in bshare]].sum()), 4)
    _bar(bshare.head(15), "What the attack-vs-benign model relies on\n(share of mean |SHAP|, top 15)",
         out / "shap_binary_top15.png", highlight=ENV_FEATURES)
    return res


def _bar(series: pd.Series, title: str, path: Path, highlight=()):
    fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(series) + 1.2))
    s = series.iloc[::-1]
    colors = ["#f47230" if i in highlight else "#257de0" for i in s.index]
    ax.barh(range(len(s)), s.values, color=colors, height=0.7)
    ax.set_yticks(range(len(s)), s.index)
    for i, v in enumerate(s.values):
        ax.text(v, i, f" {v:.1%}", va="center", fontsize=8, color=TEXT)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    if any(i in highlight for i in s.index):
        ax.text(0.99, 0.02, "orange = TCP-config feature (possible shortcut)", transform=ax.transAxes,
                ha="right", fontsize=8, color=TEXT_2)
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=float, default=1.0)
    ap.add_argument("--skip", nargs="*", default=[], choices=["shap", "ablation", "curve"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(CLEAN_FILE)
    df["split"] = load_splits(df)
    if args.sample < 1:
        df = per_label_sample(df, args.sample, 0)
        print(f"SMOKE TEST on {len(df):,} rows")
    all_feats = feature_columns(df.drop(columns="split"))
    robust = [f for f in all_feats if f not in ENV_FEATURES]
    parts = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    report = {"env_features": ENV_FEATURES, "n_all": len(all_feats), "n_robust": len(robust)}

    # 1. SHAP -----------------------------------------------------------------
    if "shap" not in args.skip:
        t = time.perf_counter()
        report["shap"] = shap_section(parts, all_feats, OUT)
        print(f"[shap] done in {time.perf_counter() - t:.0f}s:", report["shap"])

    # 2. Ablation x seeds -----------------------------------------------------
    if "ablation" not in args.skip:
        rows, dets, recalls = [], {}, {}
        for set_name, feats in (("all", all_feats), ("robust", robust)):
            for seed in SEEDS:
                t = time.perf_counter()
                bm, bmet, bdet = run_binary(parts, feats, seed)
                fm, fsum, fpc = run_family(parts, feats, seed)
                rows.append({"features": set_name, "seed": seed,
                             "bin_recall": bmet["recall"], "bin_precision": bmet["precision"],
                             "bin_false_alarms_day": bmet["false_alarms_per_day"],
                             "bin_missed": bmet["missed_attacks"], "bin_pr_auc": bmet.get("pr_auc"),
                             "fam_macro_f1": fsum["macro_f1"], "fam_min_recall": fsum["min_class_recall"],
                             "fam_false_alarms_day": fsum["false_alarms_per_day"],
                             **{f"recall_{c}": r for c, r in fpc["recall"].items()},
                             **{f"precision_{c}": p for c, p in fpc["precision"].items()}})
                dets.setdefault(set_name, []).append(bdet)
                recalls.setdefault(set_name, []).append(fpc["recall"])
                if seed == SEEDS[0] and set_name == "robust" and args.sample == 1:
                    for task, m in (("binary", bm), ("family", fm)):
                        thr = None
                        if task == "binary":
                            thr = threshold_for_fpr(parts["val"]["IsAttack"].to_numpy(),
                                                    m.predict_proba(parts["val"][feats])[:, 1], TARGET_FPR)
                        joblib.dump({"model": m, "features": feats, "threshold": thr,
                                     "classes": list(m.classes_)},
                                    MODELS_DIR / f"{task}_lightgbm_robust.joblib", compress=3)
                r = rows[-1]
                print(f"[ablation] {set_name:6s} seed={seed:<5d} bin_recall={r['bin_recall']:.4f} "
                      f"fam_macro_f1={r['fam_macro_f1']:.4f} ({time.perf_counter() - t:.0f}s)")

        res = pd.DataFrame(rows)
        res.to_csv(OUT / "ablation_runs.csv", index=False)
        agg = res.drop(columns="seed").groupby("features").agg(["mean", "std"])
        agg.to_csv(OUT / "ablation_summary.csv")
        keys = ("bin_recall", "bin_false_alarms_day", "bin_missed", "fam_macro_f1",
                "fam_min_recall", "fam_false_alarms_day", "recall_Bot", "precision_Bot")
        report["ablation"] = {  # [mean, std] over seeds
            s: {k: [round(float(agg.loc[s, (k, "mean")]), 4), round(float(agg.loc[s, (k, "std")]), 4)]
                for k in keys}
            for s in agg.index
        }

        det_table = pd.DataFrame({s: pd.concat(v, axis=1).mean(axis=1) for s, v in dets.items()})
        det_table = det_table.loc[["Benign"] + sorted(i for i in det_table.index if i != "Benign")]
        det_table.columns = ["all features", "robust (no TCP config)"]
        det_table.to_csv(OUT / "ablation_detection_by_attack.csv")
        plot_recall_table(det_table.rename(index={"Benign": "Benign (= false-alarm rate)"}),
                          "Share flagged as attack, mean of 3 seeds\n(0.1% false-alarm threshold)",
                          OUT / "ablation_detection_by_attack.png")
        rec_table = pd.DataFrame({s: pd.concat(v, axis=1).mean(axis=1) for s, v in recalls.items()})
        rec_table.columns = ["all features", "robust (no TCP config)"]
        rec_table.to_csv(OUT / "ablation_family_recall.csv")

    # 3. Learning curve (robust features, binary) ----------------------------
    if "curve" not in args.skip:
        rows = []
        for frac in LEARNING_FRACS:
            tr = per_label_sample(parts["train"], frac, 0)
            t = time.perf_counter()
            _, met, det = run_binary(parts, robust, SEEDS[0], train=tr)
            attack_types = det.drop("Benign")
            rows.append({"train_frac": frac, "train_rows": len(tr), "recall": met["recall"],
                         "false_alarms_day": met["false_alarms_per_day"], "pr_auc": met.get("pr_auc"),
                         "worst_attack_type": attack_types.idxmin(),
                         "worst_attack_recall": float(attack_types.min())})
            print(f"[curve] {frac:>5.0%} ({len(tr):,} rows) recall={met['recall']:.4f} "
                  f"worst={attack_types.idxmin()} {attack_types.min():.2f} ({time.perf_counter() - t:.0f}s)")
        curve = pd.DataFrame(rows)
        curve.to_csv(OUT / "learning_curve.csv", index=False)
        report["learning_curve"] = curve.round(4).to_dict(orient="records")
        _curve_plot(curve, OUT / "learning_curve.png")

    (OUT / "summary.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"\nReports in {OUT}")


def _curve_plot(curve: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(curve["train_rows"], curve["recall"], color="#257de0", lw=2, marker="o", ms=6)
    for x, y in zip(curve["train_rows"], curve["recall"]):
        ax.annotate(f"{y:.2%}", (x, y), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8, color=TEXT)
    ax.set_xscale("log")
    ax.set_xlabel("Training flows (log scale)", color=TEXT_2)
    ax.set_title("Attacks caught vs training data size\n(robust features, 0.1% false-alarm threshold)",
                 loc="left", fontsize=11, color=TEXT)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0, labelcolor=TEXT)
    lo = curve["recall"].min()
    ax.set_ylim(max(0, lo - (1 - lo) * 0.6 - 0.002), 1.0005)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
