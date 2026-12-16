"""Stable version-one API contract for the future web frontend.

The existing root routes remain available for Streamlit compatibility. These
routes expose the same model behavior under a versioned namespace.
"""

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, HttpUrl

from backend.database import get_analytics, get_history_item, list_history, save_prediction
from backend.schemas.predict import PredictRequest, PredictionResponse
from backend.services import model_is_loaded, predict
from backend.url_fetch import ArticleFetchError, fetch_article
from evidence_engine.service import search_evidence
from evidence_engine.claim_service import extract_article_claims
from evidence_engine.verification import verify_article
from evidence_engine.source_analysis import analyze_source
from evidence_engine.claim_report import build_claim_report
from backend.monitoring import record_prediction, snapshot
from time import perf_counter

router = APIRouter(prefix="/api/v1")


@router.get("/health")
def health():
    return {"status": "ok", "model_loaded": model_is_loaded(), "api_version": "v1"}


@router.post("/analyze", response_model=PredictionResponse)
def analyze(request: PredictRequest):
    started = perf_counter()
    try:
        result = predict(
            (request.headline + "\n" if request.headline else "") + request.text,
            request.explain,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    record_prediction(result["label"], (perf_counter() - started) * 1000)
    language = "en" if request.language == "auto" else request.language
    analysis_id, created_at = save_prediction(request.text, language, request.source_url, result)
    return {
        **result,
        "analysis_id": analysis_id,
        "language": language,
        "disclaimer": "Model confidence is not factual certainty.",
        "created_at": created_at,
    }


@router.get("/history")
def history(limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0)):
    return {"items": list_history(limit, offset), "limit": limit, "offset": offset}


@router.get("/history/{analysis_id}")
def history_detail(analysis_id: int):
    item = get_history_item(analysis_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return item


class EvidenceSearchRequest(BaseModel):
    claim: str = Field(min_length=10, max_length=2_000)


class ClaimExtractionRequest(BaseModel):
    text: str = Field(min_length=20, max_length=20_000)
    limit: int = Field(default=5, ge=1, le=10)


class EvidenceVerificationRequest(ClaimExtractionRequest):
    pass


class SourceAnalysisRequest(BaseModel):
    url: HttpUrl


class UrlAnalyzeRequest(BaseModel):
    url: HttpUrl
    language: str = Field(default="auto", pattern="^(auto|en|ta)$")
    explain: bool = True


@router.post("/analyze/url", response_model=PredictionResponse)
def analyze_url(request: UrlAnalyzeRequest):
    try:
        article = fetch_article(str(request.url))
        result = predict(article["text"], request.explain)
    except ArticleFetchError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    language = "en" if request.language == "auto" else request.language
    analysis_id, created_at = save_prediction(article["text"], language, request.url, result)
    return {
        **result,
        "analysis_id": analysis_id,
        "language": language,
        "disclaimer": "Model confidence is not factual certainty.",
        "created_at": created_at,
    }


@router.post("/evidence/search")
def evidence_search(request: EvidenceSearchRequest):
    return search_evidence(request.claim)


@router.post("/evidence/claims")
def evidence_claims(request: ClaimExtractionRequest):
    return extract_article_claims(request.text, request.limit)


@router.post("/evidence/verify")
def evidence_verify(request: EvidenceVerificationRequest):
    return verify_article(request.text, request.limit)


@router.post("/evidence/report")
def evidence_report(request: EvidenceVerificationRequest):
    return build_claim_report(request.text, request.limit)


@router.post("/source/analyze")
def source_analyze(request: SourceAnalysisRequest):
    return analyze_source(str(request.url))


@router.get("/analytics")
def analytics():
    return get_analytics()


@router.get("/monitoring")
def monitoring():
    return snapshot(model_is_loaded())


@router.get("/model-info")
def model_info():
    return {"name": "logreg_tfidf", "version": "0.1.0", "loaded": model_is_loaded()}
