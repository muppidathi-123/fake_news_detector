"""Evaluate the production classifier on an external, out-of-distribution CSV."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.evaluation.metrics import classification_metrics, confusion_matrix_values


def evaluate_external(
    dataset_path: str | Path,
    model_path: str | Path = "models/classical/logreg_tfidf.joblib",
    report_path: str | Path | None = None,
) -> dict:
    frame = pd.read_csv(dataset_path)
    missing = {"content", "label"} - set(frame.columns)
    if missing:
        raise ValueError(f"External dataset is missing columns: {sorted(missing)}")
    frame = frame.dropna(subset=["content", "label"])
    if frame.empty:
        raise ValueError("External dataset contains no usable rows")
    labels = _normalise_labels(frame["label"])
    model = joblib.load(model_path)
    predictions = model.predict(frame["content"].astype(str))
    probabilities = model.predict_proba(frame["content"].astype(str))[:, 1]
    result = {
        "dataset": str(dataset_path),
        "model": str(model_path),
        "rows": int(len(frame)),
        "evaluation_type": "external_out_of_distribution",
        "metrics": {
            **classification_metrics(labels, predictions, probabilities),
            "confusion_matrix": confusion_matrix_values(labels, predictions),
        },
        "limitations": [
            "External performance is only representative of this supplied dataset.",
            "This benchmark does not establish factual truth-detection ability.",
        ],
    }
    if report_path:
        report = Path(report_path)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _normalise_labels(labels: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(labels):
        values = labels.astype(int)
        if not set(values).issubset({0, 1}):
            raise ValueError("Numeric labels must be 0 (fake) or 1 (reliable)")
        return values
    mapping = {"fake": 0, "false": 0, "real": 1, "reliable": 1, "true": 1}
    normalised = labels.astype(str).str.strip().str.lower().map(mapping)
    if normalised.isna().any():
        raise ValueError("Text labels must be fake/false or real/reliable/true")
    return normalised.astype(int)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("--model", default="models/classical/logreg_tfidf.joblib")
    parser.add_argument("--report", default="reports/generated/external_evaluation.json")
    args = parser.parse_args()
    dataset = Path(args.dataset)
    if not dataset.is_file():
        parser.error(
            f"External dataset not found: {dataset}. Replace the example path with a real CSV "
            "containing content and label columns."
        )
    try:
        result = evaluate_external(dataset, args.model, args.report)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
