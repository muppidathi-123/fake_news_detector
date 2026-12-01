"""Evaluate the saved LSTM checkpoint on the untouched test split."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.models.lstm import create_torch_components


def evaluate(checkpoint="models/lstm/best.pt", test_path="datasets/processed/test.csv", output="reports/generated/lstm_test_metrics.json", batch_size=64):
    try:
        import torch
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise RuntimeError("Install requirements-dl.txt before evaluating the LSTM") from exc
    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}. Train the LSTM first.")
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    dataset_class, model_class = create_torch_components()
    vocabulary = saved["vocabulary"]
    test = pd.read_csv(test_path)
    loader = DataLoader(dataset_class(test["content"], test["label"], vocabulary), batch_size=batch_size)
    model = model_class(len(vocabulary))
    model.load_state_dict(saved["state_dict"])
    model.eval()
    probabilities = []
    with torch.no_grad():
        for features, _ in loader:
            probabilities.extend(torch.sigmoid(model(features)).tolist())
    predictions = [int(probability >= 0.5) for probability in probabilities]
    labels = test["label"].tolist()
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
    }
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="models/lstm/best.pt")
    parser.add_argument("--test", default="datasets/processed/test.csv")
    parser.add_argument("--output", default="reports/generated/lstm_test_metrics.json")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.test, args.output)

