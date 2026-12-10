"""Explain LightGBM decisions with exact TreeSHAP values.

LightGBM computes SHAP values itself (pred_contrib=True), so the `shap`
package isn't needed. A SHAP value says how much one feature pushed one
prediction towards (+) or away from (-) a class, in log-odds.

Used twice:
  * globally: which features the model relies on (shortcut audit)
  * per alert: "flagged because Bwd Packet Length Std was 0 and ..."
    (the API and dashboard in Stage 4)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def shap_values(model, X: pd.DataFrame) -> np.ndarray:
    """Binary: (n, F). Multiclass: (n, K, F). The bias column is dropped."""
    contrib = model.booster_.predict(X, pred_contrib=True)
    n, F = len(X), X.shape[1]
    n_classes = len(getattr(model, "classes_", [0, 1]))
    if n_classes <= 2:
        return np.asarray(contrib)[:, :F]
    return np.asarray(contrib).reshape(n, n_classes, F + 1)[:, :, :F]


def global_importance(model, X: pd.DataFrame) -> pd.DataFrame:
    """Mean |SHAP| per feature (binary), or per feature x class (multiclass)."""
    sv = shap_values(model, X)
    if sv.ndim == 2:
        return pd.DataFrame({"mean_abs_shap": np.abs(sv).mean(0)}, index=X.columns)
    return pd.DataFrame(np.abs(sv).mean(0).T, index=X.columns, columns=model.classes_)


def top_reasons(model, x: pd.DataFrame, k: int = 5, class_index: int | None = None) -> list[dict]:
    """Top-k features behind one prediction (x is a single-row DataFrame)."""
    sv = shap_values(model, x)[0]
    if sv.ndim == 2:  # multiclass: explain the predicted (or requested) class
        if class_index is None:
            class_index = int(model.predict_proba(x)[0].argmax())
        sv = sv[class_index]
    order = np.argsort(-np.abs(sv))[:k]
    return [
        {"feature": x.columns[i], "value": float(x.iloc[0, i]), "push": float(sv[i])}
        for i in order
    ]
