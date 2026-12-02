"""Load a saved model and score a machine observation."""
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "random_forest.joblib"

def predict_risk(observation: dict) -> float:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Train the models first: python -m src.train")
    model = joblib.load(MODEL_PATH)
    return float(model.predict_proba(pd.DataFrame([observation]))[0, 1])
