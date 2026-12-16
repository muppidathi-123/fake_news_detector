"""Optional, bounded passage retrieval for evidence URLs."""

import re
from typing import Any

from backend.url_fetch import ArticleFetchError, fetch_article

from evidence_engine.ranking import _tokens


def enrich_sources_with_passages(
    claim: str,
    sources: list[dict[str, Any]],
    max_sources: int = 3,
) -> list[dict[str, Any]]:
    """Fetch passages only for the highest-ranked public evidence URLs."""
    enriched = []
    for source in sources:
        if len(enriched) >= max_sources:
            enriched.append(source)
            continue
        enriched.append(retrieve_source_passage(claim, source))
    return enriched


def retrieve_source_passage(claim: str, source: dict[str, Any]) -> dict[str, Any]:
    """Attach a relevant passage, or an honest retrieval failure, to a source."""
    try:
        article = fetch_article(source["url"], max_bytes=1_000_000)
        passage = select_passage(claim, article["text"])
    except (ArticleFetchError, KeyError):
        return {**source, "passage": "", "passage_available": False, "passage_status": "unavailable"}
    if not passage:
        return {**source, "passage": "", "passage_available": False, "passage_status": "no_relevant_passage"}
    return {**source, "passage": passage, "passage_available": True, "passage_status": "available"}


def select_passage(claim: str, article_text: str, max_chars: int = 800) -> str:
    """Select the highest-overlap sentence window from fetched article text."""
    claim_tokens = _tokens(claim)
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", article_text) if part.strip()]
    candidates = []
    for index, sentence in enumerate(sentences):
        window = " ".join(sentences[index:index + 2])[:max_chars]
        overlap = len(claim_tokens & _tokens(window))
        if overlap:
            candidates.append((overlap, -index, window))
    return max(candidates)[2] if candidates else ""
