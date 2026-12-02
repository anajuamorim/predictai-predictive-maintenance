import pandas as pd
import pytest
from src.features import TARGET, split_features_target


def test_split_features_target_excludes_target_ids_and_leakage_columns():
    frame = pd.DataFrame({
        "UDI": [1, 2],
        "Product ID": ["L0001", "L0002"],
        "Type": ["L", "M"],
        "Torque [Nm]": [40.0, 50.0],
        "Machine failure": [0, 1],
        "TWF": [0, 1],
        "HDF": [0, 0],
        "PWF": [0, 0],
        "OSF": [0, 0],
        "RNF": [0, 0],
    })
    X, y = split_features_target(frame)
    assert list(X.columns) == ["Type", "Torque [Nm]"]
    assert y.tolist() == [0, 1]
    assert TARGET not in X.columns


def test_split_features_target_requires_target_column():
    with pytest.raises(ValueError, match="Machine failure"):
        split_features_target(pd.DataFrame({"Torque [Nm]": [40.0]}))
