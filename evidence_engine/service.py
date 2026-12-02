"""Evidence-provider boundary with a safe disabled default."""

import os
from typing import Any

from evidence_engine.claims import extract_claims


def search_evidence(claim: str) -> dict[str, Any]:
    """Return evidence from a configured provider, or an honest unavailable state.

    Provider integration is intentionally deferred until a concrete, reviewed
    source API and response adapter are configured. This function never turns a
    model prediction into evidence and never fabricates source records.
    """
    provider_url = os.getenv("EVIDENCE_PROVIDER_URL", "").strip()
    if not provider_url:
        return {
            "status": "not_configured",
            "verdict": "insufficient_evidence",
            "sources": [],
            "claims": extract_claims(claim),
            "message": "Evidence provider is not configured; no sources were fabricated.",
        }
    return {
        "status": "provider_pending",
        "verdict": "insufficient_evidence",
        "sources": [],
        "claims": extract_claims(claim),
        "message": "A provider URL is configured, but its reviewed adapter is not enabled yet.",
    }
