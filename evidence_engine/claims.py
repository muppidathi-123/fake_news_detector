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
