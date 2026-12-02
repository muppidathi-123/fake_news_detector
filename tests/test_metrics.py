from src.evaluation.metrics import classification_metrics


def test_probability_metrics_are_reported_and_bounded():
    result = classification_metrics(
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
    )

    assert 0.0 <= result["pr_auc"] <= 1.0
    assert 0.0 <= result["brier_score"] <= 1.0
    assert result["roc_auc"] == 1.0
