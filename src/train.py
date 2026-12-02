"""Train baseline and Random Forest models on AI4I 2020."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.data import load_data
from src.features import split_features_target
from src.evaluate import evaluate_model

ROOT = Path(__file__).resolve().parents[1]

def build_preprocessor(X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("numeric", numeric_pipe, numeric), ("categorical", categorical_pipe, categorical)])

def main():
    X, y = split_features_target(load_data())
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    models = {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1),
    }
    model_dir = ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for name, estimator in models.items():
        pipeline = Pipeline([("preprocessor", build_preprocessor(X_train)), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(pipeline, X_test, y_test, name=name)
        joblib.dump(pipeline, model_dir / f"{name}.joblib")
        results.append({"model": name, **{k: v for k, v in metrics.items() if k != "classification_report"}})
        print(f"\n{name}\n{pd.Series(results[-1]).to_string()}")
    results_frame = pd.DataFrame(results).sort_values("average_precision_pr_auc", ascending=False)
    (ROOT / "reports").mkdir(exist_ok=True)
    results_frame.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)
    print("\nModel comparison saved to reports/model_comparison.csv")

if __name__ == "__main__":
    main()
