"""Small, reproducible LSTM building blocks for Phase 5A.

Training is intentionally separate from the classical pipeline. The model is not
selected for deployment until it is evaluated on the same locked test split.
"""

from collections import Counter


PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def build_vocab(texts, min_frequency: int = 2, max_size: int = 50_000) -> dict[str, int]:
    counts = Counter(token for text in texts for token in text.lower().split())
    vocabulary = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for token, frequency in counts.most_common():
        if frequency < min_frequency or len(vocabulary) >= max_size:
            break
        vocabulary[token] = len(vocabulary)
    return vocabulary


def encode_text(text: str, vocabulary: dict[str, int], max_length: int = 300) -> list[int]:
    unknown = vocabulary[UNK_TOKEN]
    tokens = [vocabulary.get(token, unknown) for token in text.lower().split()[:max_length]]
    return tokens + [vocabulary[PAD_TOKEN]] * (max_length - len(tokens))


def create_torch_components():
    """Create PyTorch classes lazily so the classical MVP does not require torch."""
    try:
        import torch
        from torch import nn
        from torch.utils.data import Dataset
    except ImportError as exc:
        raise RuntimeError("Install requirements-dl.txt before using the LSTM model") from exc

    class NewsDataset(Dataset):
        def __init__(self, texts, labels, vocabulary, max_length=300):
            self.features = [encode_text(text, vocabulary, max_length) for text in texts]
            self.labels = list(labels)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, index):
            return torch.tensor(self.features[index], dtype=torch.long), torch.tensor(self.labels[index], dtype=torch.float32)

    class NewsLSTM(nn.Module):
        def __init__(self, vocabulary_size, embedding_dim=128, hidden_dim=128, dropout=0.3):
            super().__init__()
            self.embedding = nn.Embedding(vocabulary_size, embedding_dim, padding_idx=0)
            self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
            self.dropout = nn.Dropout(dropout)
            self.output = nn.Linear(hidden_dim * 2, 1)

        def forward(self, inputs):
            embedded = self.embedding(inputs)
            _, (hidden, _) = self.lstm(embedded)
            representation = torch.cat((hidden[-2], hidden[-1]), dim=1)
            return self.output(self.dropout(representation)).squeeze(1)

    return NewsDataset, NewsLSTM

