"""Structured, provenance-preserving claim verification reports."""

import re
from typing import Any

from evidence_engine.verification import verify_article


_ENTITY_PATTERN = re.compile(r"\b[A-Z][A-Za-z0-9-]*(?:\s+[A-Z][A-Za-z0-9-]*){0,3}\b")


def build_claim_report(article_text: str, limit: int = 5) -> dict[str, Any]:
    verification = verify_article(article_text, limit)
    claims = [_claim_record(index, item) for index, item in enumerate(verification["claims"], start=1)]
    verdicts = [claim["verdict"] for claim in claims]
    overall = _overall_assessment(verdicts)
    return {
        "claims": claims,
        "overall_assessment": overall,
        "human_review_required": True,
        "claim_provider": verification["claim_provider"],
        "message": "This report preserves evidence provenance and is not a factual oracle.",
    }


def _claim_record(index: int, item: dict[str, Any]) -> dict[str, Any]:
    sources = item.get("sources", [])
    ratings = " ".join(str(source.get("rating", "")).lower() for source in sources)
    supported = sum(word in ratings for word in ("true", "correct", "accurate"))
    contradicted = sum(word in ratings for word in ("false", "incorrect", "misleading"))
    total = supported + contradicted
    return {
        "claim_id": f"claim-{index:03d}",
        "text": item["claim"],
        "entities": _entities(item["claim"]),
        "events": [],
        "evidence": sources,
        "support_score": round(supported / total, 3) if total else 0.0,
        "contradiction_score": round(contradicted / total, 3) if total else 0.0,
        "temporal_conflict": False,
        "temporal_note": "Temporal conflict analysis requires event dates from evidence passages.",
        "verdict": item.get("synthesis", {}).get("verdict", item.get("verdict", "insufficient_evidence")),
        "synthesis": item.get("synthesis", {}),
    }


def _entities(text: str) -> list[str]:
    return list(dict.fromkeys(match.group(0) for match in _ENTITY_PATTERN.finditer(text)))


def _overall_assessment(verdicts: list[str]) -> str:
    if not verdicts:
        return "insufficient_evidence"
    unique = set(verdicts)
    if len(unique) > 1 or "mixed_evidence" in unique:
        return "mixed_evidence"
    return verdicts[0] if verdicts[0] in {"supported", "contradicted"} else "insufficient_evidence"
