"""Model-agnostic permutation importance for the trained Random Forest pipeline."""
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from src.data import load_data
from src.features import split_features_target

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "random_forest.joblib"


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Train the models first: python -m src.train")
    X, y = split_features_target(load_data())
    model = joblib.load(MODEL_PATH)
    result = permutation_importance(
        model, X, y, scoring="average_precision", n_repeats=10,
        random_state=42, n_jobs=-1,
    )
    importance = pd.DataFrame({
        "feature": X.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False)
    report_dir = ROOT / "reports"
    figure_dir = report_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    importance.to_csv(report_dir / "permutation_importance.csv", index=False)
    plot_data = importance.sort_values("importance_mean")
    ax = plot_data.plot.barh(
        x="feature", y="importance_mean", xerr="importance_std",
        legend=False, figsize=(9, 6), title="Permutation importance (average precision)",
    )
    ax.set_xlabel("Decrease in average precision after permutation")
    ax.set_ylabel("Feature")
    plt.tight_layout()
    plt.savefig(figure_dir / "permutation_importance.png", dpi=150)
    plt.close()
    print(importance.to_string(index=False))


if __name__ == "__main__":
    main()
