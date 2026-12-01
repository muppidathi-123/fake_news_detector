"""Evaluate a saved transformer on the untouched test split."""

import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd


def evaluate(
    model_dir="models/transformer",
    test_path="datasets/processed/test.csv",
    output="reports/generated/transformer_test_metrics.json",
    max_length=256,
):
    try:
        from datasets import Dataset
        from sklearn.metrics import (
            accuracy_score,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer
    except ImportError as exc:
        raise RuntimeError("Install requirements-transformers.txt before evaluation") from exc

    model_path = Path(model_dir)
    if not model_path.exists():
        raise FileNotFoundError(f"Model directory not found: {model_path}. Train the transformer first.")

    frame = pd.read_csv(test_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    def tokenize(batch):
        return tokenizer(batch["content"], truncation=True, max_length=max_length)

    dataset = Dataset.from_pandas(frame[["content", "label"]], preserve_index=False).map(
        tokenize, batched=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    trainer_options = {"model": model}
    trainer_parameter = "processing_class" if "processing_class" in inspect.signature(Trainer).parameters else "tokenizer"
    trainer_options[trainer_parameter] = tokenizer
    trainer = Trainer(**trainer_options)
    predictions = trainer.predict(dataset).predictions
    logits = predictions[0] if isinstance(predictions, tuple) else predictions
    probabilities = (np.exp(logits - logits.max(axis=1, keepdims=True)) /
                     np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True))[:, 1]
    labels = frame["label"].to_numpy()
    predicted_labels = (probabilities >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(labels, predicted_labels)),
        "precision": float(precision_score(labels, predicted_labels, zero_division=0)),
        "recall": float(recall_score(labels, predicted_labels, zero_division=0)),
        "f1": float(f1_score(labels, predicted_labels, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
    }
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/transformer")
    parser.add_argument("--test", default="datasets/processed/test.csv")
    parser.add_argument("--output", default="reports/generated/transformer_test_metrics.json")
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()
    evaluate(args.model_dir, args.test, args.output, args.max_length)
