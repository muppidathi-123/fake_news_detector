"""Article-level evidence orchestration.

This module connects claim extraction to the reviewed-source provider. It does
not infer truth from the classifier and does not create evidence records when
the provider is unavailable.
"""

from typing import Any

from evidence_engine.claim_service import extract_article_claims
from evidence_engine.service import search_evidence
from evidence_engine.summarizer import summarize_evidence


def verify_article(article_text: str, limit: int = 5) -> dict[str, Any]:
    extracted = extract_article_claims(article_text, limit)
    items = []
    for claim in extracted["claims"]:
        evidence = search_evidence(claim)
        items.append({"claim": claim, **evidence, "synthesis": summarize_evidence(claim, evidence["sources"])})
    if not items:
        status = "no_claims"
    elif any(item["status"] == "results_found" for item in items):
        status = "results_found"
    elif any(item["status"] == "provider_error" for item in items):
        status = "provider_error"
    else:
        status = "no_results"
    return {
        "status": status,
        "claim_provider": extracted["provider"],
        "claims": items,
        "message": "Evidence results are source references, not automatic proof of truth.",
    }
