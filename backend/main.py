from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.database import get_history_item, init_db, list_history, save_prediction
from backend.schemas.predict import PredictRequest, PredictionResponse
from backend.services import load_model, model_is_loaded, predict
from backend.api.v1 import router as v1_router

@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    load_model()
    yield


app = FastAPI(title="Fake News Detection API", version="0.1.0", lifespan=lifespan)
app.include_router(v1_router)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:8501", "http://127.0.0.1:8501", "http://localhost:8502", "http://127.0.0.1:8502"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model_is_loaded()}


@app.post("/predict", response_model=PredictionResponse)
def make_prediction(request: PredictRequest):
    try:
        result = predict((request.headline + "\n" if request.headline else "") + request.text, request.explain)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    language = "en" if request.language == "auto" else request.language
    analysis_id, created_at = save_prediction(request.text, language, request.source_url, result)
    return {**result, "analysis_id": analysis_id, "language": language, "disclaimer": "Model confidence is not factual certainty.", "created_at": created_at}


@app.get("/history")
def history(limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0)):
    return {"items": list_history(limit, offset), "limit": limit, "offset": offset}


@app.get("/history/{analysis_id}")
def history_detail(analysis_id: int):
    item = get_history_item(analysis_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return item


@app.post("/verify")
def verify():
    return {"verdict": "insufficient_evidence", "evidence": [], "message": "Evidence verification is planned for Phase 7 and is intentionally separate from model assessment."}


@app.get("/model-info")
def model_info():
    return {"name": "logreg_tfidf", "version": "0.1.0", "loaded": model_is_loaded()}

