"""Inspect false positives and false negatives on the locked test split."""

import argparse
from pathlib import Path

import joblib
import pandas as pd


def write_error_report(model_path="models/classical/logreg_tfidf.joblib", test_path="datasets/processed/test.csv", report_path="reports/error_analysis.md", examples=20):
    model = joblib.load(model_path)
    test = pd.read_csv(test_path)
    test["prediction"] = model.predict(test["content"])
    test["prob_reliable"] = model.predict_proba(test["content"])[:, 1]
    false_positives = test[(test["label"] == 0) & (test["prediction"] == 1)].head(examples)
    false_negatives = test[(test["label"] == 1) & (test["prediction"] == 0)].head(examples)
    lines = ["# Error analysis", "", "This report contains examples from the locked test split. It is descriptive only and must not be used to tune the model.", "", f"- False positives: {int(((test['label'] == 0) & (test['prediction'] == 1)).sum())}", f"- False negatives: {int(((test['label'] == 1) & (test['prediction'] == 0)).sum())}", ""]
    for title, frame in (("False positives", false_positives), ("False negatives", false_negatives)):
        lines.extend([f"## {title}", ""])
        if frame.empty:
            lines.append("No examples found.")
        else:
            for index, row in frame.iterrows():
                snippet = " ".join(str(row["content"]).split())[:500].replace("\n", " ")
                lines.append(f"{index + 1}. Probability reliable: {row['prob_reliable']:.4f}; {snippet}")
        lines.append("")
    output = Path(report_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    return {"false_positives": len(false_positives), "false_negatives": len(false_negatives)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/classical/logreg_tfidf.joblib")
    parser.add_argument("--test", default="datasets/processed/test.csv")
    parser.add_argument("--report", default="reports/error_analysis.md")
    args = parser.parse_args()
    write_error_report(args.model, args.test, args.report)
    print(f"Error report written to {args.report}")

