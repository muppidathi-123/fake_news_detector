"""Dataset loading and normalization for ISOT-style CSV files."""

from pathlib import Path

import pandas as pd


def load_isot(raw_dir: str | Path = "datasets/raw") -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    true_path, fake_path = raw_dir / "True.csv", raw_dir / "Fake.csv"
    missing = [str(p) for p in (true_path, fake_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing ISOT files: " + ", ".join(missing) + ". Download the dataset; it is not bundled with this project."
        )
    true_df = pd.read_csv(true_path).assign(label=1)
    fake_df = pd.read_csv(fake_path).assign(label=0)
    frame = pd.concat([true_df, fake_df], ignore_index=True)
    if "title" not in frame:
        frame["title"] = ""
    if "text" not in frame:
        raise ValueError("ISOT CSV files must contain a 'text' column")
    frame["title"] = frame["title"].fillna("")
    frame["text"] = frame["text"].fillna("")
    frame["content"] = (frame["title"] + " " + frame["text"]).str.strip()
    frame = frame[frame["content"].str.len() > 0].copy()
    frame["_normalised_content"] = frame["content"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    frame = frame.drop_duplicates(subset=["_normalised_content"]).drop(columns=["_normalised_content"])
    return frame[["content", "label"]].sample(frac=1, random_state=42).reset_index(drop=True)

