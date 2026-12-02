"""Optional SHAP and LIME explanations for the text model.

These integrations are deliberately optional because both packages add weight
and may not be available in every local or deployment environment. The API
reports availability explicitly instead of silently presenting a linear
explanation as SHAP or LIME output.
"""

from typing import Any


def _ranked(values: list[tuple[str, float]], limit: int) -> list[dict[str, Any]]:
    ranked = sorted(values, key=lambda item: abs(item[1]), reverse=True)[:limit]
    return [
        {
            "token": token,
            "weight": round(float(weight), 4),
            "direction": "reliable" if weight > 0 else "fake",
        }
        for token, weight in ranked
        if weight != 0
    ]


def explain_with_shap(model, text: str, limit: int = 10) -> dict[str, Any]:
    try:
        import shap
    except ImportError:
        return {"status": "not_installed", "items": []}

    try:
        explainer = shap.Explainer(model.predict_proba, shap.maskers.Text(model.tokenizer if hasattr(model, "tokenizer") else None))
        explanation = explainer([text], max_evals=max(100, limit * 20))
        values = explanation.values[0]
        tokens = explanation.data[0]
        if getattr(values, "ndim", 1) > 1:
            values = values[:, 1]
        items = _ranked([(str(token), float(value)) for token, value in zip(tokens, values)], limit)
        return {"status": "available", "items": items}
    except Exception as exc:  # optional integrations must never break prediction
        return {"status": "error", "items": [], "message": str(exc)}


def explain_with_lime(model, text: str, limit: int = 10) -> dict[str, Any]:
    try:
        from lime.lime_text import LimeTextExplainer
    except ImportError:
        return {"status": "not_installed", "items": []}

    try:
        explainer = LimeTextExplainer(class_names=["fake", "reliable"], random_state=42)
        explanation = explainer.explain_instance(
            text,
            model.predict_proba,
            labels=[1],
            num_features=limit,
            num_samples=200,
        )
        return {
            "status": "available",
            "items": _ranked(explanation.as_list(label=1), limit),
        }
    except Exception as exc:  # optional integrations must never break prediction
        return {"status": "error", "items": [], "message": str(exc)}


def build_explainability(model, text: str, limit: int = 10) -> dict[str, Any]:
    """Return independent explanation methods with explicit availability."""
    return {
        "linear": {"status": "available", "items": []},
        "shap": explain_with_shap(model, text, limit),
        "lime": explain_with_lime(model, text, limit),
    }
