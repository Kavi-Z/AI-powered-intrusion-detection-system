"""Metrics that are honest on imbalanced intrusion data, and plots of them.

Accuracy is reported but never used to pick a model: 85% of flows are benign,
so "always say benign" already scores 85%. What matters instead:
  * macro-F1           every class counts equally, so rare attacks matter
  * per-class recall   which attacks slip through
  * false-positive rate, turned into "false alarms per day": the number a
    security team actually feels
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

# ~372k benign flows per capture day in this dataset (1,862,522 / 5 days)
BENIGN_FLOWS_PER_DAY = 372_504

# Sequential blue ramp (light -> dark), from the dataviz reference palette
BLUES = LinearSegmentedColormap.from_list(
    "ids_blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
TEXT = "#191919"
TEXT_2 = "#666666"


# --------------------------------------------------------------------------- #
# Binary: attack vs benign
# --------------------------------------------------------------------------- #
def threshold_for_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    """Lowest threshold whose false-positive rate on benign flows is <= max_fpr."""
    benign = np.sort(scores[y_true == 0])
    k = int(np.floor(max_fpr * len(benign)))  # benign flows we allow above threshold
    if k == 0:
        return float(np.nextafter(benign[-1], np.inf))
    thr = benign[len(benign) - k]
    # Tied scores: if too many benign flows sit exactly on the threshold, step above them
    if np.sum(benign >= thr) > k:
        thr = np.nextafter(thr, np.inf)
    return float(thr)


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn)
    out = {
        "threshold": float(threshold),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "f1": f1_score(y_true, y_pred),
        "fpr": fpr,
        "false_alarms_per_day": fpr * BENIGN_FLOWS_PER_DAY,
        "missed_attacks": int(fn),
        "accuracy": accuracy_score(y_true, y_pred),
    }
    if len(np.unique(scores)) > 1:
        out["pr_auc"] = average_precision_score(y_true, scores)
        out["roc_auc"] = roc_auc_score(y_true, scores)
    return {k: float(v) if isinstance(v, (np.floating, float)) else v for k, v in out.items()}


def detection_by_attack(labels: pd.Series, y_pred: np.ndarray) -> pd.Series:
    """Share of each raw label flagged as an attack (for Benign: the FPR)."""
    return pd.Series(y_pred, index=labels.index).groupby(labels.astype(str)).mean()


# --------------------------------------------------------------------------- #
# Multiclass: which attack family
# --------------------------------------------------------------------------- #
def multiclass_metrics(y_true, y_pred, classes: list[str]) -> tuple[dict, pd.DataFrame]:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    per_class = pd.DataFrame(
        {"precision": p, "recall": r, "f1": f, "support": s}, index=pd.Index(classes, name="class")
    )
    benign_pred = np.asarray(y_pred)[np.asarray(y_true) == "Benign"]
    fpr = float(np.mean(benign_pred != "Benign"))
    summary = {
        "macro_f1": float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=classes, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "min_class_recall": float(r.min()),
        "fpr": fpr,
        "false_alarms_per_day": fpr * BENIGN_FLOWS_PER_DAY,
    }
    return summary, per_class


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def _style(ax):
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _heatmap(ax, values: np.ndarray, fmt, vmax: float):
    ax.imshow(values, cmap=BLUES, vmin=0, vmax=vmax, aspect="auto")
    # thin white gaps between cells
    ax.set_xticks(np.arange(values.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(values.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=8,
                    color="#ffffff" if v > 0.55 * vmax else TEXT)


def plot_confusion(y_true, y_pred, classes: list[str], title: str, path: Path) -> None:
    """Rows = true class, normalised so each row sums to 1 (the diagonal is recall)."""
    cm = confusion_matrix(y_true, y_pred, labels=classes).astype(float)
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    _heatmap(ax, norm, lambda v: "" if v == 0 else ("<.01" if v < 0.01 else f"{v:.2f}"), 1.0)
    ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right")
    ax.set_yticks(range(len(classes)), [f"{c}  (n={int(n):,})" for c, n in zip(classes, cm.sum(1))])
    ax.set_xlabel("Predicted family", color=TEXT_2)
    ax.set_ylabel("True family", color=TEXT_2)
    ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_recall_table(table: pd.DataFrame, title: str, path: Path) -> None:
    """Rows = attack type, columns = model, cell = share detected."""
    fig, ax = plt.subplots(figsize=(1.6 + 1.25 * table.shape[1], 0.42 * table.shape[0] + 1.4))
    _heatmap(ax, table.to_numpy(dtype=float),
             lambda v: f"{v:.3f}" if 0 < v < 0.01 else f"{v:.2f}", 1.0)
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=20, ha="right")
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.xaxis.tick_top()
    plt.setp(ax.get_xticklabels(), rotation=20, ha="left")
    ax.set_title(title, color=TEXT, loc="left", fontsize=11, pad=30)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
