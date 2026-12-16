"""Compare simple text-distribution indicators across reference and external data."""

import argparse
import json
import re
from pathlib import Path

import joblib
import pandas as pd


def analyze_drift(
    reference_path: str | Path,
    external_path: str | Path,
    model_path: str | Path = "models/classical/logreg_tfidf.joblib",
    report_path: str | Path | None = None,
) -> dict:
    reference = _load_content(reference_path)
    external = _load_content(external_path)
    model = joblib.load(model_path)
    vocabulary = set(model.named_steps["tfidf"].vocabulary_)
    reference_tokens = _tokens(reference)
    external_tokens = _tokens(external)
    result = {
        "reference_dataset": str(reference_path),
        "external_dataset": str(external_path),
        "reference_rows": len(reference),
        "external_rows": len(external),
        "indicators": {
            "reference_average_characters": round(float(reference.str.len().mean()), 2),
            "external_average_characters": round(float(external.str.len().mean()), 2),
            "reference_average_tokens": round(float(reference.map(lambda value: len(_tokens([value]))).mean()), 2),
            "external_average_tokens": round(float(external.map(lambda value: len(_tokens([value]))).mean()), 2),
            "external_token_overlap_with_model_vocabulary": round(
                len(external_tokens & vocabulary) / len(external_tokens), 4
            ) if external_tokens else 0.0,
            "external_unique_tokens": len(external_tokens),
        },
        "interpretation": "These indicators describe distribution shift; they do not prove model failure or factuality.",
    }
    if report_path:
        report = Path(report_path)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _load_content(path: str | Path) -> pd.Series:
    frame = pd.read_csv(path)
    if "content" not in frame.columns:
        raise ValueError(f"Dataset is missing content column: {path}")
    values = frame["content"].dropna().astype(str)
    if values.empty:
        raise ValueError(f"Dataset contains no content rows: {path}")
    return values


def _tokens(values: list[str] | pd.Series) -> set[str]:
    return {token.lower() for value in values for token in re.findall(r"[A-Za-z0-9]{3,}", value)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference")
    parser.add_argument("external")
    parser.add_argument("--model", default="models/classical/logreg_tfidf.joblib")
    parser.add_argument("--report", default="reports/generated/drift_analysis.json")
    args = parser.parse_args()
    print(json.dumps(analyze_drift(args.reference, args.external, args.model, args.report), indent=2))
