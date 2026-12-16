"""Structured, provenance-preserving claim verification reports."""

import re
from typing import Any

from evidence_engine.verification import verify_article
from evidence_engine.temporal import analyze_temporal_context


_ENTITY_PATTERN = re.compile(r"\b[A-Z][A-Za-z0-9-]*(?:\s+[A-Z][A-Za-z0-9-]*){0,3}\b")


def build_claim_report(article_text: str, limit: int = 5) -> dict[str, Any]:
    verification = verify_article(article_text, limit)
    claims = [_claim_record(index, item) for index, item in enumerate(verification["claims"], start=1)]
    verdicts = [claim["verdict"] for claim in claims]
    overall = _overall_assessment(verdicts)
    graph = _evidence_graph(claims)
    return {
        "claims": claims,
        "evidence_graph": graph,
        "overall_assessment": overall,
        "human_review_required": True,
        "claim_provider": verification["claim_provider"],
        "message": "This report preserves evidence provenance and is not a factual oracle.",
    }


def _claim_record(index: int, item: dict[str, Any]) -> dict[str, Any]:
    sources = []
    for source_index, source in enumerate(item.get("sources", []), start=1):
        sources.append({
            **source,
            "source_id": f"claim-{index:03d}-source-{source_index:03d}",
        })
    ratings = " ".join(str(source.get("rating", "")).lower() for source in sources)
    supported = sum(word in ratings for word in ("true", "correct", "accurate"))
    contradicted = sum(word in ratings for word in ("false", "incorrect", "misleading"))
    total = supported + contradicted
    temporal = analyze_temporal_context(item["claim"], sources)
    return {
        "claim_id": f"claim-{index:03d}",
        "text": item["claim"],
        "entities": _entities(item["claim"]),
        "events": [{"date": value} for value in temporal["claim_dates"]],
        "evidence": sources,
        "support_score": round(supported / total, 3) if total else 0.0,
        "contradiction_score": round(contradicted / total, 3) if total else 0.0,
        "temporal_conflict": temporal["temporal_conflict"],
        "temporal_note": temporal["note"],
        "temporal_context": temporal,
        "verdict": item.get("synthesis", {}).get("verdict", item.get("verdict", "insufficient_evidence")),
        "synthesis": item.get("synthesis", {}),
    }


def _entities(text: str) -> list[str]:
    return list(dict.fromkeys(match.group(0) for match in _ENTITY_PATTERN.finditer(text)))


def _evidence_graph(claims: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Build a provenance graph from claims and provider-returned sources."""
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    for claim in claims:
        claim_id = claim["claim_id"]
        nodes.append({"id": claim_id, "type": "claim", "text": claim["text"]})
        for source in claim["evidence"]:
            source_id = source["source_id"]
            nodes.append({
                "id": source_id,
                "type": "source",
                "url": source.get("url", ""),
                "publisher": source.get("publisher", ""),
                "passage_available": source.get("passage_available", False),
            })
            relation = _source_relation(source.get("rating", ""))
            edges.append({"from": source_id, "to": claim_id, "relation": relation})
    return {"nodes": nodes, "edges": edges}


def _source_relation(rating: str) -> str:
    normalized = rating.lower()
    if any(word in normalized for word in ("false", "incorrect", "misleading")):
        return "contradicts"
    if any(word in normalized for word in ("true", "correct", "accurate")):
        return "supports"
    return "related_to"


def _overall_assessment(verdicts: list[str]) -> str:
    if not verdicts:
        return "insufficient_evidence"
    unique = set(verdicts)
    if len(unique) > 1 or "mixed_evidence" in unique:
        return "mixed_evidence"
    return verdicts[0] if verdicts[0] in {"supported", "contradicted"} else "insufficient_evidence"
