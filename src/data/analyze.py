"""Generate a leakage-aware analysis report for the ISOT dataset."""

import argparse
import re
from collections import Counter
from pathlib import Path

import pandas as pd


def _read_dataset(raw_dir: str | Path) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    true_df = pd.read_csv(raw_dir / "True.csv").assign(label="reliable")
    fake_df = pd.read_csv(raw_dir / "Fake.csv").assign(label="fake")
    frame = pd.concat([true_df, fake_df], ignore_index=True)
    for column in ("title", "text", "subject", "date"):
        if column not in frame:
            frame[column] = ""
        frame[column] = frame[column].fillna("").astype(str)
    frame["content"] = (frame["title"] + " " + frame["text"]).str.strip()
    return frame


def _normalise(value: str) -> str:
    return re.sub(r"\W+", " ", value.lower(), flags=re.UNICODE).strip()


def _top_words(values: pd.Series, count: int = 20) -> list[tuple[str, int]]:
    words = re.findall(r"[a-z]{3,}", " ".join(values).lower())
    stopwords = {"the", "and", "that", "this", "with", "from", "have", "were", "for", "are", "said", "their", "they", "about", "would", "which"}
    return [(word, frequency) for word, frequency in Counter(word for word in words if word not in stopwords).most_common(count)]


def analyse(raw_dir="datasets/raw", report_path="reports/dataset_analysis.md") -> dict:
    frame = _read_dataset(raw_dir)
    exact_duplicates = int(frame["content"].duplicated().sum())
    normalised_duplicates = int(frame.assign(normalised=frame["content"].map(_normalise))["normalised"].duplicated().sum())
    reuters_matches = int(frame["content"].str.contains(r"\(Reuters\)", case=False, regex=True).sum())
    report = {
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "class_counts": frame["label"].value_counts().to_dict(),
        "missing_text": int(frame["text"].str.strip().eq("").sum()),
        "exact_duplicates": exact_duplicates,
        "normalised_duplicates": normalised_duplicates,
        "reuters_mentions": reuters_matches,
        "text_length": {label: {"mean": round(float(group.str.len().mean()), 2), "median": round(float(group.str.len().median()), 2)} for label, group in frame.groupby("label")["content"]},
        "subjects": frame.groupby(["subject", "label"]).size().unstack(fill_value=0).to_dict(),
        "date_ranges": {
            label: {
                "min": str(parsed.min().date()) if parsed.notna().any() else "unavailable",
                "max": str(parsed.max().date()) if parsed.notna().any() else "unavailable",
                "unparseable": int(parsed.isna().sum()),
            }
            for label, group in frame.groupby("label")
            for parsed in [pd.to_datetime(group["date"], errors="coerce", format="mixed")]
        },
        "top_words": {label: _top_words(group) for label, group in frame.groupby("label")["content"]},
    }
    output = Path(report_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Dataset analysis", "", "Generated from the local ISOT CSV files. These values are execution results, not assumptions.", "", f"- Total rows: {report['rows']}", f"- Class counts: {report['class_counts']}", f"- Empty text rows: {report['missing_text']}", f"- Exact duplicate rows: {report['exact_duplicates']}", f"- Normalised duplicate rows: {report['normalised_duplicates']}", f"- Rows containing `(Reuters)`: {report['reuters_mentions']}", "", "## Leakage warnings", "", "- `subject` and date distributions must not be used as model features without a documented justification.", "- Reuters markers and publisher-format phrases are potential publisher leakage; the preprocessing pipeline removes the common Reuters prefix.", "- Duplicate removal happens before splitting to avoid train/test contamination.", "- Date values are parsed defensively; unparseable values are counted and excluded from date ranges.", "", "## Text lengths", "", "| Label | Mean characters | Median characters |", "|---|---:|---:|"]
    lines.extend(f"| {label} | {values['mean']} | {values['median']} |" for label, values in report["text_length"].items())
    lines.extend(["", "## Subject distribution", "", "```text", str(report["subjects"]), "```", "", "## Date ranges", "", "```text", str(report["date_ranges"]), "```", "", "## Frequent words", ""])
    for label, words in report["top_words"].items():
        lines.append(f"- {label}: {', '.join(f'{word} ({count})' for word, count in words)}")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="datasets/raw")
    parser.add_argument("--report", default="reports/dataset_analysis.md")
    args = parser.parse_args()
    result = analyse(args.raw_dir, args.report)
    print(f"Analysed {result['rows']} rows; report written to {args.report}")

