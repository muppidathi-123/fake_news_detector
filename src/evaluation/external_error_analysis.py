"""Generate a reviewable error report for an external evaluation dataset."""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.evaluation.evaluate_external import _normalise_labels


def write_external_error_report(
    dataset_path: str | Path,
    model_path: str | Path = "models/classical/logreg_tfidf.joblib",
    report_path: str | Path = "reports/generated/external_error_analysis.md",
    examples: int = 20,
) -> dict[str, int]:
    frame = pd.read_csv(dataset_path)
    missing = {"content", "label"} - set(frame.columns)
    if missing:
        raise ValueError(f"External dataset is missing columns: {sorted(missing)}")
    frame = frame.dropna(subset=["content", "label"]).copy()
    frame["label"] = _normalise_labels(frame["label"])
    model = joblib.load(model_path)
    frame["prediction"] = model.predict(frame["content"].astype(str))
    frame["prob_reliable"] = model.predict_proba(frame["content"].astype(str))[:, 1]
    false_positives = frame[(frame["label"] == 0) & (frame["prediction"] == 1)].head(examples)
    false_negatives = frame[(frame["label"] == 1) & (frame["prediction"] == 0)].head(examples)
    lines = [
        "# External error analysis",
        "",
        "This report is descriptive. It must not be used as proof of factual truth detection or as the only basis for retraining.",
        "",
        f"- Dataset rows: {len(frame)}",
        f"- False positives (reliable predicted fake): {int(((frame['label'] == 0) & (frame['prediction'] == 1)).sum())}",
        f"- False negatives (fake predicted reliable): {int(((frame['label'] == 1) & (frame['prediction'] == 0)).sum())}",
        "",
    ]
    for title, subset in (("False positives", false_positives), ("False negatives", false_negatives)):
        lines.extend([f"## {title}", ""])
        if subset.empty:
            lines.append("No examples found.")
        else:
            for index, row in subset.iterrows():
                snippet = " ".join(str(row["content"]).split())[:500]
                lines.append(f"{index + 1}. Reliable probability: {row['prob_reliable']:.4f}; {snippet}")
        lines.append("")
    output = Path(report_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    return {"false_positives": len(false_positives), "false_negatives": len(false_negatives)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("--model", default="models/classical/logreg_tfidf.joblib")
    parser.add_argument("--report", default="reports/generated/external_error_analysis.md")
    args = parser.parse_args()
    print(write_external_error_report(args.dataset, args.model, args.report))
