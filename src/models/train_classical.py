"""Train and persist the Phase 4 Logistic Regression baseline."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.data.split import create_splits
from src.evaluation.metrics import classification_metrics, confusion_matrix_values
from src.features.tfidf import build_vectorizer


def model_candidates():
    return {
        "logreg_tfidf": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "naive_bayes_tfidf": MultinomialNB(alpha=0.1),
        "random_forest_tfidf": RandomForestClassifier(n_estimators=150, n_jobs=-1, class_weight="balanced", random_state=42),
    }


def train(raw_dir="datasets/raw", model_dir="models/classical", report_dir="reports/generated", selected=None):
    processed_dir = Path("datasets/processed")
    train_file = processed_dir / "train.csv"
    validation_file = processed_dir / "validation.csv"
    test_file = processed_dir / "test.csv"
    if not (train_file.exists() and validation_file.exists() and test_file.exists()):
        create_splits(raw_dir=raw_dir, output_dir=processed_dir)
    train_frame = pd.read_csv(train_file)
    validation_frame = pd.read_csv(validation_file)
    test_frame = pd.read_csv(test_file)
    x_train, y_train = train_frame["content"], train_frame["label"]
    x_validation, y_validation = validation_frame["content"], validation_frame["label"]
    x_test, y_test = test_frame["content"], test_frame["label"]
    selected = selected or list(model_candidates())
    model_path, report_path = Path(model_dir), Path(report_dir)
    model_path.mkdir(parents=True, exist_ok=True)
    report_path.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, classifier in model_candidates().items():
        if name not in selected:
            continue
        pipeline = Pipeline([("tfidf", build_vectorizer()), ("classifier", classifier)])
        pipeline.fit(x_train, y_train)
        validation_predictions = pipeline.predict(x_validation)
        validation_probabilities = pipeline.predict_proba(x_validation)[:, 1]
        test_predictions = pipeline.predict(x_test)
        test_probabilities = pipeline.predict_proba(x_test)[:, 1]
        results[name] = {
            "validation": {**classification_metrics(y_validation, validation_predictions, validation_probabilities), "confusion_matrix": confusion_matrix_values(y_validation, validation_predictions)},
            "test": {**classification_metrics(y_test, test_predictions, test_probabilities), "confusion_matrix": confusion_matrix_values(y_test, test_predictions)},
        }
        joblib.dump(pipeline, model_path / f"{name}.joblib")
    (report_path / "classical_comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="datasets/raw")
    parser.add_argument("--model", choices=["logreg_tfidf", "naive_bayes_tfidf", "random_forest_tfidf"], default=None)
    args = parser.parse_args()
    train(raw_dir=args.raw_dir, selected=[args.model] if args.model else None)

