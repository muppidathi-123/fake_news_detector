"""Train the Phase 5A LSTM on the prepared train/validation CSV files."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.lstm import build_vocab, create_torch_components


def train(epochs=8, batch_size=64, patience=2, seed=42, data_dir="datasets/processed", model_dir="models/lstm"):
    try:
        import torch
        from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
        from torch import nn
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise RuntimeError("Install requirements-dl.txt before training the LSTM") from exc

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(data_dir)
    train_frame = pd.read_csv(data_path / "train.csv")
    validation_frame = pd.read_csv(data_path / "validation.csv")
    vocabulary = build_vocab(train_frame["content"], min_frequency=2)
    dataset_class, model_class = create_torch_components()
    train_loader = DataLoader(dataset_class(train_frame["content"], train_frame["label"], vocabulary), batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(dataset_class(validation_frame["content"], validation_frame["label"], vocabulary), batch_size=batch_size)
    model = model_class(len(vocabulary)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    best_loss, epochs_without_improvement = float("inf"), 0
    history = []
    output = Path(model_dir)
    output.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(features), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())
        model.eval()
        validation_losses, actual, predicted, probabilities = [], [], [], []
        with torch.no_grad():
            for features, labels in validation_loader:
                logits = model(features.to(device))
                validation_losses.append(criterion(logits, labels.to(device)).item())
                probabilities.extend(torch.sigmoid(logits).cpu().tolist())
                actual.extend(labels.tolist())
        predicted = [int(probability >= 0.5) for probability in probabilities]
        validation_loss = float(np.mean(validation_losses))
        row = {"epoch": epoch, "train_loss": float(np.mean(train_losses)), "validation_loss": validation_loss, "validation_f1": float(f1_score(actual, predicted, zero_division=0)), "validation_accuracy": float(accuracy_score(actual, predicted)), "validation_roc_auc": float(roc_auc_score(actual, probabilities))}
        history.append(row)
        print(row)
        if validation_loss < best_loss:
            best_loss, epochs_without_improvement = validation_loss, 0
            torch.save({"state_dict": model.state_dict(), "vocabulary": vocabulary, "seed": seed}, output / "best.pt")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break
    (output / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    train(epochs=args.epochs, batch_size=args.batch_size)

