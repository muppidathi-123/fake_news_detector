"""Reusable classification metrics."""

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true, y_pred, probabilities=None) -> dict[str, float]:
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    if probabilities is not None:
        result["roc_auc"] = float(roc_auc_score(y_true, probabilities))
        result["pr_auc"] = float(average_precision_score(y_true, probabilities))
        result["brier_score"] = float(brier_score_loss(y_true, probabilities))
    return result


def confusion_matrix_values(y_true, y_pred) -> list[list[int]]:
    """Return a JSON-friendly matrix in the fixed order fake, reliable."""
    return confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

