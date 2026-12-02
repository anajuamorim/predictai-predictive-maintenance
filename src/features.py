"""Feature preparation with leakage-safe column selection."""
import pandas as pd

TARGET = "Machine failure"
LEAKAGE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
ID_COLUMNS = ["UDI", "Product ID"]

def split_features_target(frame: pd.DataFrame):
    """Return X and y while excluding identifiers and post-outcome labels."""
    if TARGET not in frame.columns:
        raise ValueError(f"Target column '{TARGET}' was not found.")
    excluded = [c for c in [TARGET, *LEAKAGE_COLUMNS, *ID_COLUMNS] if c in frame.columns]
    return frame.drop(columns=excluded), frame[TARGET].astype(int)
