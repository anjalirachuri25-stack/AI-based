import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "creditcard.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)


def train():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Download the Kaggle credit card fraud dataset as creditcard.csv."
        )
    data = pd.read_csv(DATA_PATH)
    required = {"Time", "Amount", "Class"}
    if not required.issubset(data.columns):
        raise ValueError("Dataset must contain Time, Amount, and Class columns.")
    pca_columns = [column for column in data.columns if column.startswith("V")]
    if not pca_columns:
        raise ValueError("Dataset does not contain PCA feature columns.")
    data = data.dropna(subset=["Time", "Amount", "Class"])
    data[pca_columns] = data[pca_columns].fillna(data[pca_columns].median())

    X = data[[pca_columns[0]]] if False else data[["Time"] + pca_columns + ["Amount"]].copy()
    X["Amount"] = np.log1p(X["Amount"].clip(lower=0))
    y = data["Class"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=120,
        max_depth=18,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]

    threshold = 0.30
    predictions = (probabilities >= threshold).astype(int)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }

    joblib.dump(model, MODEL_DIR / "fraud_model.joblib")
    metadata = {
        "feature_columns": list(X.columns),
        "median_pca": [float(data[column].median()) for column in pca_columns],
        "high_amount_threshold": float(data["Amount"].quantile(0.95)),
        "threshold": threshold,
        "metrics": metrics,
    }
    joblib.dump(metadata, MODEL_DIR / "model_metadata.joblib")
    print("Model trained successfully.")
    print(classification_report(y_test, predictions, target_names=["Genuine", "Fraud"]))
    print("Metrics:", metrics)


if __name__ == "__main__":
    train()
