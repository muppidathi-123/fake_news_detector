"""Create reproducible train/validation/test CSV files from the ISOT data."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.load import load_isot


def create_splits(raw_dir="datasets/raw", output_dir="datasets/processed", seed=42):
    data = load_isot(raw_dir)
    train, remainder = train_test_split(data, test_size=0.30, random_state=seed, stratify=data["label"])
    validation, test = train_test_split(remainder, test_size=0.50, random_state=seed, stratify=remainder["label"])
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name, frame in (("train", train), ("validation", validation), ("test", test)):
        frame.to_csv(destination / f"{name}.csv", index=False)
        print(f"{name}: {len(frame)} rows; labels={frame['label'].value_counts().to_dict()}")
    return train, validation, test


if __name__ == "__main__":
    create_splits()

