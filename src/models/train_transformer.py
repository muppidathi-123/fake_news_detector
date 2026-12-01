"""Colab-ready transformer fine-tuning entry point.

Use a GPU runtime for this module. DistilBERT is the default to reduce memory use.
"""

import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd


def train(model_name="distilbert-base-uncased", data_dir="datasets/processed", output_dir="models/transformer", epochs=2, max_length=256):
    try:
        from datasets import Dataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments
    except ImportError as exc:
        raise RuntimeError("Install requirements-transformers.txt before transformer training") from exc
    import torch
    if not torch.cuda.is_available():
        print("Warning: no CUDA GPU detected; transformer training will be slow on CPU.")
    data_path = Path(data_dir)
    train_frame = pd.read_csv(data_path / "train.csv")
    validation_frame = pd.read_csv(data_path / "validation.csv")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize(batch):
        return tokenizer(batch["content"], truncation=True, max_length=max_length)

    train_dataset = Dataset.from_pandas(train_frame[["content", "label"]], preserve_index=False).map(tokenize, batched=True)
    validation_dataset = Dataset.from_pandas(validation_frame[["content", "label"]], preserve_index=False).map(tokenize, batched=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    def compute_metrics(eval_prediction):
        from sklearn.metrics import accuracy_score, f1_score
        logits, labels = eval_prediction
        predictions = np.argmax(logits, axis=-1)
        return {"accuracy": accuracy_score(labels, predictions), "f1_macro": f1_score(labels, predictions, average="macro", zero_division=0)}

    training_options = dict(
        output_dir=output_dir,
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=epochs,
        weight_decay=0.01,
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        report_to="none",
        fp16=torch.cuda.is_available(),
    )
    # Transformers renamed this argument in newer releases.
    strategy_parameter = "eval_strategy" if "eval_strategy" in inspect.signature(TrainingArguments).parameters else "evaluation_strategy"
    training_options[strategy_parameter] = "epoch"
    arguments = TrainingArguments(**training_options)
    trainer_options = {
        "model": model,
        "args": arguments,
        "train_dataset": train_dataset,
        "eval_dataset": validation_dataset,
        "data_collator": DataCollatorWithPadding(tokenizer=tokenizer),
        "compute_metrics": compute_metrics,
    }
    # Trainer renamed tokenizer= to processing_class= in newer releases.
    trainer_parameter = "processing_class" if "processing_class" in inspect.signature(Trainer).parameters else "tokenizer"
    trainer_options[trainer_parameter] = tokenizer
    trainer = Trainer(**trainer_options)
    trainer.train()
    metrics = trainer.evaluate()
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    trainer.save_model(output_dir)
    (Path(output_dir) / "validation_metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()
    train(model_name=args.model, epochs=args.epochs, max_length=args.max_length)

