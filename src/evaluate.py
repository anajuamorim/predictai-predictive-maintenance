"""Evaluation helpers for imbalanced binary classification."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, average_precision_score, classification_report, ConfusionMatrixDisplay, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]

def evaluate_model(model, X_test, y_test, threshold=0.5, name="model"):
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision_pr_auc": float(average_precision_score(y_test, probabilities)),
        "classification_report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
    }
    output_dir = ROOT / "reports"
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"{name}_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    ConfusionMatrixDisplay.from_predictions(y_test, predictions)
    plt.title(f"{name} — confusion matrix (threshold={threshold})")
    plt.tight_layout()
    plt.savefig(figures_dir / f"{name}_confusion_matrix.png", dpi=150)
    plt.close()
    return metrics
