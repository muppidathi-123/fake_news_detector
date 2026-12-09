"""Structured claim extraction with an optional LLM and safe local fallback."""

import json
import os
from typing import Any

import httpx

from evidence_engine.claims import extract_claims, validate_claims


def extract_article_claims(article_text: str, limit: int = 5) -> dict[str, Any]:
    """Extract verifiable claims without allowing unsupported text to escape.

    The LLM is optional. If no compatible endpoint is configured, the service
    returns sentence-based claims so local development remains functional.
    """
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()
    if not api_key or not model:
        claims = extract_claims(article_text, limit)
        return _result("fallback", claims, "LLM is not configured; local sentence extraction was used.")

    base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    prompt = (
        "Extract only independently verifiable factual claims from the article. "
        "Return JSON exactly as {\"claims\":[{\"text\":\"exact sentence from article\","
        "\"claim_type\":\"event|number|quote|other\"}]}. "
        "Do not paraphrase, infer, or invent claims. Exclude opinions and questions. "
        f"Return at most {limit} claims.\n\nARTICLE:\n{article_text}"
    )
    try:
        response = httpx.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": "You extract claims for evidence retrieval."},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=15.0,
        )
        response.raise_for_status()
        payload = response.json()
        content = payload["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        candidates = [item.get("text", "") for item in parsed.get("claims", []) if isinstance(item, dict)]
        claims = validate_claims(article_text, candidates, limit)
        return _result("llm", claims, "Claims were extracted by the configured LLM and checked against the article text.")
    except (httpx.HTTPError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        claims = extract_claims(article_text, limit)
        return _result("fallback", claims, f"LLM extraction failed ({type(exc).__name__}); local extraction was used.")


def _result(provider: str, claims: list[str], message: str) -> dict[str, Any]:
    return {
        "status": "claims_found" if claims else "no_claims",
        "provider": provider,
        "claims": claims,
        "message": message,
    }
