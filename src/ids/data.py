"""Load and clean the raw CIC-IDS2017 CSVs.

Known problems in this dataset, all handled here:
  * column names have leading/trailing spaces (' Label')
  * 'Flow Bytes/s' and 'Flow Packets/s' contain inf and NaN
  * 'Fwd Header Length.1' is an exact copy of 'Fwd Header Length'
  * several columns are constant (always 0) and carry no information
  * hundreds of thousands of duplicate rows
  * web-attack labels contain a broken dash character ('Web Attack � XSS')
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FILE_DAY, LABEL_COL, LABEL_FAMILY


def normalize_label(raw: str) -> str:
    """Turn messy raw labels into the clean names used in LABEL_FAMILY."""
    s = re.sub(r"[^\x20-\x7E]+", " ", str(raw))  # drop broken characters
    s = re.sub(r"\s+", " ", s).strip()
    if s.upper() == "BENIGN":
        return "Benign"
    if s.startswith("Web Attack"):
        low = s.lower()
        if "brute" in low:
            return "Web Attack Brute Force"
        if "xss" in low:
            return "Web Attack XSS"
        if "sql" in low:
            return "Web Attack Sql Injection"
    return s


def day_from_filename(path: Path) -> str:
    for word, day in FILE_DAY.items():
        if word.lower() in path.name.lower():
            return day
    return "Unknown"


def find_raw_files(dirs) -> list[Path]:
    """Parquet files if present (faster, pre-processed), otherwise CSVs."""
    for pattern in ("*.parquet", "*.csv"):
        files = sorted(f for d in dirs if d.exists() for f in d.rglob(pattern))
        if files:
            return files
    return []


def load_file(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, encoding="latin-1", low_memory=False)
    df.columns = df.columns.str.strip()
    df[LABEL_COL] = df[LABEL_COL].astype(str).map(normalize_label)

    # Shrink memory: float64/int64 -> 32-bit. 2.8M rows fit comfortably then.
    for col in df.columns:
        if col == LABEL_COL:
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].astype(np.float32)

    df["Day"] = day_from_filename(path)
    df["SourceFile"] = path.name
    return df


def clean(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    log = print if verbose else (lambda *a, **k: None)
    n0 = len(df)

    # 1. Exact duplicate column
    if "Fwd Header Length.1" in df.columns:
        df = df.drop(columns=["Fwd Header Length.1"])

    feature_cols = [c for c in df.columns if c not in (LABEL_COL, "Day", "SourceFile")]

    # 2. inf / NaN -> drop those rows (only a few thousand)
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    bad = df[feature_cols].isna().any(axis=1)
    log(f"Rows with inf/NaN dropped: {bad.sum():,}")
    df = df[~bad]

    # 3. Negative values in counters/durations are capture artefacts; clip to 0
    neg = (df[feature_cols] < 0).sum().sum()
    log(f"Negative values clipped to 0: {neg:,}")
    df[feature_cols] = df[feature_cols].clip(lower=0)

    # 4. Constant columns
    constant = [c for c in feature_cols if df[c].nunique() <= 1]
    log(f"Constant columns dropped ({len(constant)}): {constant}")
    df = df.drop(columns=constant)
    feature_cols = [c for c in feature_cols if c not in constant]

    # 5. Duplicate flows (same features + label)
    before = len(df)
    df = df.drop_duplicates(subset=feature_cols + [LABEL_COL])
    log(f"Duplicate rows dropped: {before - len(df):,}")

    # 6. Attack family + binary target
    unknown = set(df[LABEL_COL].unique()) - set(LABEL_FAMILY)
    if unknown:
        raise ValueError(f"Labels missing from LABEL_FAMILY: {unknown}")
    df["Family"] = df[LABEL_COL].map(LABEL_FAMILY)
    df["IsAttack"] = (df[LABEL_COL] != "Benign").astype(np.int8)

    for col in (LABEL_COL, "Family", "Day", "SourceFile"):
        df[col] = df[col].astype("category")

    log(f"Rows: {n0:,} -> {len(df):,}  |  feature columns: {len(feature_cols)}")
    return df.reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    meta = {LABEL_COL, "Family", "IsAttack", "Day", "SourceFile"}
    return [c for c in df.columns if c not in meta]
