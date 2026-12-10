"""Clean all raw files (Parquet or CSV) into one Parquet file and print a class report.

    python scripts/prepare_data.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from ids.config import CLEAN_FILE, LABEL_COL, RAW_DIRS, REPORTS_DIR  # noqa: E402
from ids.data import clean, find_raw_files, load_file  # noqa: E402


def main() -> None:
    files = find_raw_files(RAW_DIRS)
    if not files:
        sys.exit(f"No data files in {RAW_DIRS}. Run scripts/download_data.py first.")

    frames = []
    for f in files:
        print(f"Loading {f.name} ...")
        frames.append(load_file(f))
    df = pd.concat(frames, ignore_index=True)
    del frames

    print("\n--- Cleaning ---")
    df = clean(df)

    CLEAN_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CLEAN_FILE, index=False)
    print(f"\nSaved {CLEAN_FILE}  ({CLEAN_FILE.stat().st_size / 1e6:.0f} MB)")

    # Class report: what the models will have to deal with
    report = (
        df.groupby(["Family", LABEL_COL], observed=True)
        .size()
        .rename("rows")
        .reset_index()
        .sort_values("rows", ascending=False)
    )
    report["percent"] = (100 * report["rows"] / len(df)).round(4)
    by_day = pd.crosstab(df["Family"], df["Day"])

    REPORTS_DIR.mkdir(exist_ok=True)
    report.to_csv(REPORTS_DIR / "class_distribution.csv", index=False)
    by_day.to_csv(REPORTS_DIR / "family_by_day.csv")

    print("\n--- Class distribution ---")
    print(report.to_string(index=False))
    print("\n--- Attack family by capture day (for time-based splits) ---")
    print(by_day.to_string())


if __name__ == "__main__":
    main()
