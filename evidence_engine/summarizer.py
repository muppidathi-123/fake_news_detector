"""Optional grounded synthesis over retrieved fact-check sources."""

import json
import os
from typing import Any

import httpx


ALLOWED_VERDICTS = {"supported", "contradicted", "mixed_evidence", "insufficient_evidence"}


def summarize_evidence(claim: str, sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize only source records returned by the evidence provider."""
    if not sources:
        return {
            "status": "insufficient_evidence",
            "verdict": "insufficient_evidence",
            "summary": "No reviewed sources were returned, so no evidence summary was generated.",
            "source_urls": [],
        }

    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()
    if not api_key or not model:
        return {
            "status": "not_configured",
            "verdict": "insufficient_evidence",
            "summary": "LLM synthesis is not configured; review the returned sources directly.",
            "source_urls": [source["url"] for source in sources],
        }

    source_payload = [
        {
            "url": source.get("url", ""),
            "title": source.get("title", ""),
            "publisher": source.get("publisher", ""),
            "publication_date": source.get("publication_date", ""),
            "rating": source.get("rating", ""),
        }
        for source in sources
    ]
    prompt = (
        "Assess the claim using only the supplied fact-check review records. "
        "Do not use outside knowledge and do not invent citations. Return JSON exactly as "
        '{"verdict":"supported|contradicted|mixed_evidence|insufficient_evidence",'
        '"summary":"brief evidence-based explanation","source_urls":["exact source URL"]}.\n\n'
        f"CLAIM:\n{claim}\n\nSOURCES:\n{json.dumps(source_payload, ensure_ascii=False)}"
    )
    base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    try:
        response = httpx.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": "You synthesize supplied fact-check records and nothing else."},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=15.0,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        result = json.loads(content)
        verdict = result.get("verdict")
        summary = result.get("summary")
        source_urls = result.get("source_urls")
        valid_urls = {source["url"] for source in sources}
        if verdict not in ALLOWED_VERDICTS or not isinstance(summary, str) or not isinstance(source_urls, list):
            raise ValueError("invalid synthesis schema")
        if any(url not in valid_urls for url in source_urls):
            raise ValueError("synthesis cited an unknown source")
        return {
            "status": "available",
            "verdict": verdict,
            "summary": summary[:2_000],
            "source_urls": source_urls,
        }
    except (httpx.HTTPError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        return {
            "status": "provider_error",
            "verdict": "insufficient_evidence",
            "summary": f"Evidence synthesis failed ({type(exc).__name__}); review the sources directly.",
            "source_urls": [source["url"] for source in sources],
        }
