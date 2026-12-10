"""One fixed train / validation / test split, saved to disk so every stage
(baselines, anomaly detection, SHAP, the API) is judged on the same rows.

Why not split by day? In CIC-IDS2017 each attack type appears on exactly one
day, so a day-based split would put some attack families only in the test set.
Instead we stratify on (Label, Day): every label keeps the same share in train,
validation and test. Testing on *unseen* attacks is Stage 3's job (leave-one-
attack-out with the anomaly detector).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import LABEL_COL, PROCESSED_DIR

SPLIT_FILE = PROCESSED_DIR / "splits.parquet"


def make_splits(df: pd.DataFrame, val: float = 0.15, test: float = 0.15, seed: int = 42) -> pd.Series:
    strata = df[LABEL_COL].astype(str) + "|" + df["Day"].astype(str)
    idx = np.arange(len(df))
    train_idx, rest_idx = train_test_split(
        idx, test_size=val + test, stratify=strata, random_state=seed
    )
    val_idx, test_idx = train_test_split(
        rest_idx, test_size=test / (val + test), stratify=strata.iloc[rest_idx], random_state=seed
    )
    split = np.empty(len(df), dtype=object)
    split[train_idx], split[val_idx], split[test_idx] = "train", "val", "test"
    return pd.Series(split, index=df.index, name="split").astype("category")


def load_splits(df: pd.DataFrame) -> pd.Series:
    """Load the saved split, or create and save it the first time."""
    if SPLIT_FILE.exists():
        s = pd.read_parquet(SPLIT_FILE)["split"]
        if len(s) == len(df):
            s.index = df.index
            return s
        print("Saved split does not match the data (was it re-cleaned?); rebuilding.")
    s = make_splits(df)
    s.to_frame().to_parquet(SPLIT_FILE, index=False)
    return s
