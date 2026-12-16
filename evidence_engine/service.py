"""Evidence-provider boundary with a safe disabled default."""

import os
from typing import Any
from urllib.parse import urlparse

import httpx

from evidence_engine.claims import extract_claims
from evidence_engine.ranking import rank_evidence
from evidence_engine.passages import enrich_sources_with_passages
from evidence_engine.semantic import semantic_rerank


def search_evidence(claim: str) -> dict[str, Any]:
    """Return evidence from a configured provider, or an honest unavailable state.

    Provider integration is intentionally deferred until a concrete, reviewed
    source API and response adapter are configured. This function never turns a
    model prediction into evidence and never fabricates source records.
    """
    api_key = os.getenv("GOOGLE_FACT_CHECK_API_KEY", "").strip()
    if not api_key:
        return {
            "status": "not_configured",
            "verdict": "insufficient_evidence",
            "sources": [],
            "claims": extract_claims(claim),
            "message": "Evidence provider is not configured; no sources were fabricated.",
        }

    try:
        response = httpx.get(
            "https://factchecktools.googleapis.com/v1alpha1/claims:search",
            params={"query": claim, "languageCode": "en", "pageSize": 10, "key": api_key},
            timeout=8.0,
        )
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return {
            "status": "provider_error",
            "verdict": "insufficient_evidence",
            "sources": [],
            "claims": extract_claims(claim),
            "message": f"Evidence provider unavailable: {type(exc).__name__}.",
        }

    sources = rank_evidence(claim, _normalize_sources(payload.get("claims", [])))
    if os.getenv("EVIDENCE_PASSAGE_RETRIEVAL", "false").lower() == "true":
        sources = enrich_sources_with_passages(claim, sources)
    sources = semantic_rerank(claim, sources)
    return {
        "status": "results_found" if sources else "no_results",
        "verdict": _summarize_verdict(sources),
        "sources": sources,
        "claims": extract_claims(claim),
        "message": "Results are fact-check reviews, not an automatic determination of truth.",
    }


def _normalize_sources(claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    for claim in claims:
        claim_text = claim.get("text", "")
        for review in claim.get("claimReview", []):
            url = review.get("url", "")
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                continue
            publisher = review.get("publisher") or {}
            sources.append(
                {
                    "claim": claim_text,
                    "url": url,
                    "title": review.get("title", ""),
                    "publisher": publisher.get("name", ""),
                    "publisher_site": publisher.get("site", ""),
                    "publication_date": review.get("reviewDate", ""),
                    "rating": review.get("textualRating", ""),
                }
            )
    return sources


def _summarize_verdict(sources: list[dict[str, Any]]) -> str:
    ratings = " ".join(str(source.get("rating", "")).lower() for source in sources)
    has_supported = any(word in ratings for word in ("true", "correct", "accurate"))
    has_contradicted = any(word in ratings for word in ("false", "incorrect", "misleading"))
    if has_supported and has_contradicted:
        return "mixed_evidence"
    if has_contradicted:
        return "contradicted"
    if has_supported:
        return "supported"
    return "insufficient_evidence"
