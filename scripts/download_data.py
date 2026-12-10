"""Download CIC-IDS2017 from Kaggle into data/raw.

Needs a Kaggle API key at %USERPROFILE%\\.kaggle\\kaggle.json
(Kaggle -> Settings -> API -> Create New Token).

    python scripts/download_data.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ids.config import KAGGLE_DATASET, RAW_DIR  # noqa: E402


def main() -> None:
    key = Path.home() / ".kaggle" / "kaggle.json"
    if not key.exists():
        sys.exit(
            f"No Kaggle key found at {key}.\n"
            "Create one at kaggle.com -> Settings -> API -> Create New Token, "
            "and save the file there."
        )

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {KAGGLE_DATASET} -> {RAW_DIR} (about 230 MB zipped)...")
    api.dataset_download_files(KAGGLE_DATASET, path=str(RAW_DIR), unzip=True, quiet=False)

    csvs = sorted(RAW_DIR.rglob("*.csv"))
    print(f"Done: {len(csvs)} CSV files")
    for f in csvs:
        print(f"  {f.relative_to(RAW_DIR)}  ({f.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
