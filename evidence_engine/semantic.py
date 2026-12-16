"""Optional semantic reranking for retrieved evidence."""

import os
from functools import lru_cache
from typing import Any


def semantic_rerank(claim: str, sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rerank sources with embeddings when the optional dependency is configured.

    The deterministic rank is preserved when the package/model is unavailable.
    """
    model_name = os.getenv("EVIDENCE_EMBEDDING_MODEL", "").strip()
    if not model_name or not sources:
        return sources
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np

        model = _load_model(model_name, SentenceTransformer)
        source_texts = [_source_text(source) for source in sources]
        vectors = model.encode([claim, *source_texts], normalize_embeddings=True)
        scores = np.asarray(vectors[1:]) @ np.asarray(vectors[0])
    except (ImportError, OSError, RuntimeError, ValueError):
        return sources

    reranked = []
    for source, score in zip(sources, scores):
        reranked.append({
            **source,
            "semantic_relevance_score": round(float(score), 4),
            "ranking_method": "embedding_cosine_similarity",
        })
    reranked.sort(key=lambda item: item["semantic_relevance_score"], reverse=True)
    for index, source in enumerate(reranked, start=1):
        source["evidence_rank"] = index
    return reranked


def _source_text(source: dict[str, Any]) -> str:
    return " ".join(
        str(source.get(field, ""))
        for field in ("claim", "title", "publisher", "rating", "passage")
    )


@lru_cache(maxsize=2)
def _load_model(model_name: str, constructor):
    return constructor(model_name)
