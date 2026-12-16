"""Deterministic ranking for returned evidence records.

The current provider returns fact-check review metadata rather than article
passages. This module ranks only the records we actually received and labels
that limitation explicitly; it does not manufacture snippets or relevance
claims from unavailable content.
"""

import re
from typing import Any


_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]{3,}")
_STOPWORDS = {
    "about", "after", "been", "being", "from", "have", "into", "that",
    "their", "there", "these", "they", "this", "were", "which", "with",
}


def rank_evidence(claim: str, sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return source records ranked by transparent token overlap with a claim."""
    claim_tokens = _tokens(claim)
    ranked: list[dict[str, Any]] = []
    for source in sources:
        searchable = " ".join(
            str(source.get(field, ""))
            for field in ("claim", "title", "publisher", "rating")
        )
        source_tokens = _tokens(searchable)
        overlap = len(claim_tokens & source_tokens)
        score = round(overlap / len(claim_tokens), 3) if claim_tokens else 0.0
        ranked.append(
            {
                **source,
                "relevance_score": score,
                "evidence_rank": 0,
                "evidence_type": "fact_check_review_metadata",
                "passage_available": False,
            }
        )
    ranked.sort(key=lambda item: (-item["relevance_score"], item.get("publication_date", "")))
    for index, source in enumerate(ranked, start=1):
        source["evidence_rank"] = index
    return ranked


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in _TOKEN_PATTERN.findall(text) if token.lower() not in _STOPWORDS}
