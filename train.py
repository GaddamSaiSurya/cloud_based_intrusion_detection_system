import os
import json
import glob
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from preprocess import TrafficPreprocessor, load_dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "nsl_kdd")
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")


def find_nsl_files() -> tuple[str, str]:
    csv_files = sorted(
	glob.glob(os.path.join(DATA_DIR, "*.csv"))
	+ glob.glob(os.path.join(DATA_DIR, "*.txt"))
	)
    if len(csv_files) < 2:
        raise FileNotFoundError(
            f"Place your NSL-KDD train and test CSV files inside: {DATA_DIR}"
        )
    train_candidates = [f for f in csv_files if "train" in os.path.basename(f).lower() or "20" in os.path.basename(f).lower()]
    test_candidates = [f for f in csv_files if "test" in os.path.basename(f).lower()]

    train_path = train_candidates[0] if train_candidates else csv_files[0]
    test_path = test_candidates[0] if test_candidates else csv_files[1]
    return train_path, test_path


def run_training(train_path: str, test_path: str, dataset_name: str = "NSL-KDD") -> dict:
    print(f"Loading training data: {train_path}")
    train_df = load_dataset(train_path, dataset_type="nsl_kdd")
    print(f"Loading test data:     {test_path}")
    test_df = load_dataset(test_path, dataset_type="nsl_kdd")

    preprocessor = TrafficPreprocessor(top_k_features=30)
    X_train, y_train, _ = preprocessor.fit_transform(train_df)
    X_test = preprocessor.transform(test_df)
    y_test = test_df["attack_category"]

    print("Training Random Forest classifier...")
    rf_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=20,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)

    y_pred = rf_model.predict(X_test)
    labels = sorted(list(set(y_train.unique()).union(set(y_test.unique()))))

    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    # Top 10 most important features for interpretability
    feat_imp = sorted(
        zip(preprocessor.selected_features, rf_model.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )[:10]

    metrics = {
        "dataset": dataset_name,
        "train_records": int(len(train_df)),
        "test_records": int(len(test_df)),
        "selected_feature_count": int(len(preprocessor.selected_features)),
        "accuracy": round(float(acc) * 100, 2),
        "precision": round(float(prec) * 100, 2),
        "recall": round(float(rec) * 100, 2),
        "f1_score": round(float(f1) * 100, 2),
        "labels": labels,
        "confusion_matrix": cm.tolist(),
        "test_class_distribution": {str(k): int(v) for k, v in y_test.value_counts().to_dict().items()},
        "top_features": [
            {"feature": name, "importance": round(float(score) * 100, 2)}
            for name, score in feat_imp
        ],
    }

    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    preprocessor.save(ARTIFACT_DIR)
    joblib.dump(rf_model, os.path.join(ARTIFACT_DIR, "rf_model.joblib"))
    test_df.to_pickle(os.path.join(ARTIFACT_DIR, "test_samples.pkl"))

    with open(os.path.join(ARTIFACT_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Training complete! Saved artifacts to:", ARTIFACT_DIR)
    print(f"Accuracy: {metrics['accuracy']}% | Precision: {metrics['precision']}% | Recall: {metrics['recall']}% | F1: {metrics['f1_score']}%")
    return metrics


if __name__ == "__main__":
    tr, te = find_nsl_files()
    run_training(tr, te)