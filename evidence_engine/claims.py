"""Conservative claim extraction for evidence workflows.

This is a routing aid, not a truth classifier. It selects sentence-sized
claims for later source retrieval and never assigns a verdict.
"""

import re


def extract_claims(text: str, limit: int = 5) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+|\r?\n+", text.strip())
    claims: list[str] = []
    for sentence in sentences:
        normalized = " ".join(sentence.split())
        if len(normalized) < 20 or normalized.endswith("?"):
            continue
        if normalized not in claims:
            claims.append(normalized)
        if len(claims) >= limit:
            break
    return claims


def normalize_claim_text(value: str) -> str:
    """Normalize whitespace for safe comparison with source article text."""
    return " ".join(value.split())


def validate_claims(article_text: str, claims: list[str], limit: int = 5) -> list[str]:
    """Keep only unique claims whose exact text occurs in the source article.

    This prevents a future LLM adapter from returning claims that were not
    actually present in the submitted article.
    """
    source = normalize_claim_text(article_text)
    accepted: list[str] = []
    for claim in claims:
        normalized = normalize_claim_text(claim)
        if len(normalized) < 20 or normalized in accepted:
            continue
        if normalized in source:
            accepted.append(normalized)
        if len(accepted) >= limit:
            break
    return accepted
