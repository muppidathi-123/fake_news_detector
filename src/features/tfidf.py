"""TF-IDF feature construction."""

from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessing.cleaner import clean_text


def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        preprocessor=clean_text,
        lowercase=False,
        ngram_range=(1, 2),
        max_features=50_000,
        sublinear_tf=True,
        min_df=2,
    )

