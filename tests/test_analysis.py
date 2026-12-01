import pandas as pd

from src.data.analyze import _normalise, _top_words
from src.evaluation.report import write_comparison_report
from src.evaluation.calibration import classify_probability


def test_normalise_collapses_punctuation_and_case():
    assert _normalise("Hello, WORLD!") == "hello world"


def test_top_words_excludes_common_stopwords():
    result = _top_words(pd.Series(["The important claim claim is here"]))
    assert result[0] == ("claim", 2)


def test_comparison_report_uses_executed_metrics(tmp_path):
    metrics = tmp_path / "metrics.json"
    metrics.write_text('{"logreg_tfidf": {"validation": {"f1_macro": 0.8, "roc_auc": 0.9}, "test": {"f1_macro": 0.7, "roc_auc": 0.85}}}', encoding="utf-8")
    report = tmp_path / "comparison.md"
    write_comparison_report(metrics, report)
    assert "0.8000" in report.read_text(encoding="utf-8")


def test_calibration_marks_uncertain_probability_inconclusive():
    assert classify_probability(0.55, 0.45)[0] == "inconclusive"
    assert classify_probability(0.20, 0.80)[0] == "likely_reliable"

