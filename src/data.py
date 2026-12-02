"""Download and load the UCI AI4I 2020 dataset."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DATA_PATH = RAW_DIR / "ai4i2020.csv"

def download_dataset() -> Path:
    """Fetch dataset 601 from UCI and save a local CSV copy."""
    from ucimlrepo import fetch_ucirepo
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dataset = fetch_ucirepo(id=601)
    frame = pd.concat([dataset.data.features.copy(), dataset.data.targets.copy()], axis=1)
    frame.to_csv(DATA_PATH, index=False)
    return DATA_PATH

def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        download_dataset()
    return pd.read_csv(DATA_PATH)

if __name__ == "__main__":
    print(f"Dataset saved to: {download_dataset()}")
