"""Inference orchestration; model loading is isolated from API routes."""

import os
from pathlib import Path

import joblib

from src.evaluation.calibration import classify_probability
from src.explainability.explain_linear import explain_pipeline
from src.explainability.optional_methods import build_explainability

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/classical/logreg_tfidf.joblib"))
_model = None


def load_model():
    global _model
    if MODEL_PATH.exists():
        _model = joblib.load(MODEL_PATH)
    return _model


def model_is_loaded() -> bool:
    return _model is not None


def predict(text: str, explain: bool = True):
    model = _model or load_model()
    if model is None:
        raise RuntimeError("No trained model found. Run: python -m src.models.train_classical")
    probabilities = model.predict_proba([text])[0]
    fake, reliable = float(probabilities[0]), float(probabilities[1])
    label, confidence = classify_probability(fake, reliable)
    explanation = explain_pipeline(model, text) if explain else []
    explainability = build_explainability(model, text) if explain else {
        "linear": {"status": "disabled", "items": []},
        "shap": {"status": "disabled", "items": []},
        "lime": {"status": "disabled", "items": []},
    }
    explainability["linear"]["items"] = explanation
    return {
        "label": label,
        "confidence": confidence,
        "probabilities": {"fake": fake, "reliable": reliable},
        "explanation": explanation,
        "explainability": explainability,
        "model": {"name": "logreg_tfidf", "version": "0.1.0"},
    }

