"""Shared model helpers so every stage trains models the same way."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

SEED = 42


def sqrt_balanced_weights(y: pd.Series) -> np.ndarray:
    """Rare classes count more, but an 11-row class can't dominate training."""
    counts = y.value_counts()
    w = np.sqrt(len(y) / (len(counts) * counts))
    return y.map(w).to_numpy(dtype=np.float32)


def make_lgbm(task: str, seed: int = SEED) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary" if task == "binary" else "multiclass",
        n_estimators=2000, learning_rate=0.05, num_leaves=63,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        n_jobs=-1, random_state=seed, verbose=-1,
    )


def fit_lgbm(task, X_tr, y_tr, X_val, y_val, seed: int = SEED) -> lgb.LGBMClassifier:
    model = make_lgbm(task, seed)
    model.fit(
        X_tr, y_tr, sample_weight=sqrt_balanced_weights(y_tr),
        eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    return model
