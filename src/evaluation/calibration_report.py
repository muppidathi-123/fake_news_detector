"""Measure whether predicted probabilities match observed accuracy."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.evaluation.evaluate_external import _normalise_labels


def calibration_report(
    dataset_path: str | Path,
    model_path: str | Path = "models/classical/logreg_tfidf.joblib",
    bins: int = 10,
    report_path: str | Path | None = None,
) -> dict:
    frame = pd.read_csv(dataset_path)
    missing = {"content", "label"} - set(frame.columns)
    if missing:
        raise ValueError(f"External dataset is missing columns: {sorted(missing)}")
    frame = frame.dropna(subset=["content", "label"])
    labels = _normalise_labels(frame["label"])
    model = joblib.load(model_path)
    probabilities = model.predict_proba(frame["content"].astype(str))[:, 1]
    confidence = probabilities.copy()
    confidence[probabilities < 0.5] = 1 - probabilities[probabilities < 0.5]
    predictions = (probabilities >= 0.5).astype(int)
    rows = []
    weighted_error = 0.0
    for index in range(bins):
        lower, upper = index / bins, (index + 1) / bins
        mask = (confidence >= lower) & ((confidence < upper) if index < bins - 1 else (confidence <= upper))
        count = int(mask.sum())
        if not count:
            continue
        accuracy = float((predictions[mask] == labels.to_numpy()[mask]).mean())
        average_confidence = float(confidence[mask].mean())
        weighted_error += abs(average_confidence - accuracy) * count / len(labels)
        rows.append({"lower": lower, "upper": upper, "count": count, "confidence": round(average_confidence, 4), "accuracy": round(accuracy, 4)})
    result = {
        "dataset": str(dataset_path),
        "model": str(model_path),
        "expected_calibration_error": round(weighted_error, 4),
        "bins": rows,
        "warning": "Calibration measured on this dataset does not establish real-world probability reliability.",
    }
    if report_path:
        output = Path(report_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("--model", default="models/classical/logreg_tfidf.joblib")
    parser.add_argument("--report", default="reports/generated/calibration_report.json")
    args = parser.parse_args()
    print(json.dumps(calibration_report(args.dataset, args.model, report_path=args.report), indent=2))
