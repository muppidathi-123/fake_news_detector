"""Inspect probability thresholds without changing the production threshold."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.evaluation.evaluate_external import _normalise_labels


def evaluate_thresholds(
    dataset_path: str | Path,
    model_path: str | Path = "models/classical/logreg_tfidf.joblib",
    thresholds: tuple[float, ...] = tuple(round(value / 10, 1) for value in range(1, 10)),
) -> dict:
    frame = pd.read_csv(dataset_path)
    missing = {"content", "label"} - set(frame.columns)
    if missing:
        raise ValueError(f"External dataset is missing columns: {sorted(missing)}")
    labels = _normalise_labels(frame.dropna(subset=["content", "label"])["label"])
    content = frame.dropna(subset=["content", "label"])["content"].astype(str)
    model = joblib.load(model_path)
    probabilities = model.predict_proba(content)[:, 1]
    rows = []
    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)
        rows.append({
            "threshold": threshold,
            "accuracy": round(float(accuracy_score(labels, predictions)), 4),
            "precision_reliable": round(float(precision_score(labels, predictions, zero_division=0)), 4),
            "recall_reliable": round(float(recall_score(labels, predictions, zero_division=0)), 4),
            "f1_reliable": round(float(f1_score(labels, predictions, zero_division=0)), 4),
        })
    best = max(rows, key=lambda row: row["f1_reliable"])
    return {
        "dataset": str(dataset_path),
        "model": str(model_path),
        "evaluation_type": "threshold_sweep_only",
        "recommended_threshold_for_review": best["threshold"],
        "warning": "Do not change the production threshold without validation on a representative, independently labeled dataset.",
        "thresholds": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("--model", default="models/classical/logreg_tfidf.joblib")
    parser.add_argument("--report", default="reports/generated/threshold_analysis.json")
    args = parser.parse_args()
    result = evaluate_thresholds(args.dataset, args.model)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
