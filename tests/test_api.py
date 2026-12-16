from fastapi.testclient import TestClient

from backend.main import app
from evidence_engine.ranking import rank_evidence
from evidence_engine.passages import select_passage
from evidence_engine.semantic import semantic_rerank
from evidence_engine.temporal import analyze_temporal_context
from src.evaluation.evaluate_external import _normalise_labels
from src.evaluation.evaluate_external import evaluate_external
from src.evaluation.external_error_analysis import write_external_error_report
from src.evaluation.threshold_analysis import evaluate_thresholds
from src.evaluation.drift_analysis import analyze_drift
from src.evaluation.calibration_report import calibration_report


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_versioned_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        assert response.json()["api_version"] == "v1"


def test_monitoring_endpoint_returns_telemetry_shape():
    with TestClient(app) as client:
        response = client.get("/api/v1/monitoring")
    assert response.status_code == 200
    payload = response.json()
    assert "predictions_total" in payload
    assert "latency_ms" in payload


def test_evidence_endpoint_does_not_fabricate_sources():
    with TestClient(app) as client:
        response = client.post("/api/v1/evidence/search", json={"claim": "The council approved the plan."})
        assert response.status_code == 200
        assert response.json()["sources"] == []
        assert response.json()["claims"]


def test_claim_extraction_endpoint_has_safe_fallback():
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/evidence/claims",
            json={"text": "The council approved a new transport plan on Tuesday."},
        )
    assert response.status_code == 200
    assert response.json()["provider"] == "fallback"
    assert response.json()["claims"]


def test_article_evidence_verification_keeps_provider_unconfigured_honest():
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/evidence/verify",
            json={"text": "The council approved a new transport plan on Tuesday."},
        )
    assert response.status_code == 200
    assert response.json()["status"] == "no_results"
    assert response.json()["claims"][0]["verdict"] == "insufficient_evidence"
    assert response.json()["claims"][0]["synthesis"]["status"] == "insufficient_evidence"


def test_source_analysis_returns_indicators_not_a_reliability_verdict():
    with TestClient(app) as client:
        response = client.post("/api/v1/source/analyze", json={"url": "https://example.com/news"})
    assert response.status_code == 200
    assert response.json()["assessment"] == "review_required"
    assert response.json()["indicators"]["https"] is True


def test_claim_report_returns_structured_review_fields():
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/evidence/report",
            json={"text": "The council approved a new transport plan on Tuesday."},
        )
    assert response.status_code == 200
    report = response.json()
    assert report["overall_assessment"] == "insufficient_evidence"
    assert report["human_review_required"] is True
    assert report["claims"][0]["claim_id"] == "claim-001"
    assert "support_score" in report["claims"][0]
    assert "nodes" in report["evidence_graph"]
    assert "edges" in report["evidence_graph"]


def test_evidence_ranking_is_transparent_about_missing_passages():
    ranked = rank_evidence(
        "The council approved the transport plan.",
        [
            {"url": "https://example.com/1", "claim": "The council approved the transport plan.", "title": "Review"},
            {"url": "https://example.com/2", "claim": "A different claim", "title": "Other"},
        ],
    )
    assert ranked[0]["evidence_rank"] == 1
    assert ranked[0]["relevance_score"] >= ranked[1]["relevance_score"]
    assert ranked[0]["evidence_type"] == "fact_check_review_metadata"
    assert ranked[0]["passage_available"] is False


def test_passage_selector_returns_claim_relevant_text_only():
    passage = select_passage(
        "The council approved the transport plan.",
        "An unrelated introduction. The council approved the transport plan on Tuesday. More context follows.",
    )
    assert "council approved" in passage


def test_semantic_ranking_is_disabled_without_model_configuration(monkeypatch):
    monkeypatch.delenv("EVIDENCE_EMBEDDING_MODEL", raising=False)
    sources = [{"url": "https://example.com/review"}]
    assert semantic_rerank("A claim", sources) == sources


def test_temporal_check_flags_only_reviews_predating_dated_claim():
    result = analyze_temporal_context(
        "The policy changed in 2024.",
        [{"publication_date": "2023-06-01"}],
    )
    assert result["temporal_conflict"] is True
    assert result["claim_dates"] == ["2024-01-01"]


def test_external_evaluation_normalises_supported_text_labels():
    labels = _normalise_labels(__import__("pandas").Series(["fake", "reliable", "true", "false"]))
    assert labels.tolist() == [0, 1, 1, 0]


def test_external_evaluation_rejects_missing_schema(tmp_path):
    dataset = tmp_path / "external.csv"
    dataset.write_text("headline,label\nExample,1\n", encoding="utf-8")
    try:
        evaluate_external(dataset, "missing-model.joblib")
    except ValueError as exc:
        assert "missing columns" in str(exc)
    else:
        raise AssertionError("Expected the external schema validation to fail")


def test_external_error_report_rejects_missing_schema(tmp_path):
    dataset = tmp_path / "external.csv"
    dataset.write_text("headline,label\nExample,1\n", encoding="utf-8")
    try:
        write_external_error_report(dataset, "missing-model.joblib")
    except ValueError as exc:
        assert "missing columns" in str(exc)
    else:
        raise AssertionError("Expected external error analysis schema validation to fail")


def test_threshold_analysis_rejects_missing_schema(tmp_path):
    dataset = tmp_path / "external.csv"
    dataset.write_text("headline,label\nExample,1\n", encoding="utf-8")
    try:
        evaluate_thresholds(dataset, "missing-model.joblib")
    except ValueError as exc:
        assert "missing columns" in str(exc)
    else:
        raise AssertionError("Expected threshold analysis schema validation to fail")


def test_drift_analysis_rejects_missing_content_column(tmp_path):
    reference = tmp_path / "reference.csv"
    external = tmp_path / "external.csv"
    reference.write_text("headline,label\nExample,1\n", encoding="utf-8")
    external.write_text("headline,label\nExample,1\n", encoding="utf-8")
    try:
        analyze_drift(reference, external, "missing-model.joblib")
    except ValueError as exc:
        assert "content column" in str(exc)
    else:
        raise AssertionError("Expected drift analysis schema validation to fail")


def test_calibration_report_rejects_missing_content_column(tmp_path):
    dataset = tmp_path / "external.csv"
    dataset.write_text("headline,label\nExample,1\n", encoding="utf-8")
    try:
        calibration_report(dataset, "missing-model.joblib")
    except ValueError as exc:
        assert "missing columns" in str(exc)
    else:
        raise AssertionError("Expected calibration schema validation to fail")


def test_analytics_endpoint_returns_real_database_shape():
    with TestClient(app) as client:
        response = client.get("/api/v1/analytics")
        assert response.status_code == 200
        assert "total_articles" in response.json()
        assert "label_distribution" in response.json()


def test_predict_validates_short_text():
    with TestClient(app) as client:
        response = client.post("/predict", json={"text": "too short"})
    assert response.status_code == 422


def test_history_detail_returns_not_found_for_unknown_analysis():
    with TestClient(app) as client:
        response = client.get("/history/999999999")
    assert response.status_code == 404


def test_url_analysis_blocks_private_network_targets():
    with TestClient(app) as client:
        response = client.post("/api/v1/analyze/url", json={"url": "http://127.0.0.1:8000/article"})
    assert response.status_code == 400
    assert "Private or local" in response.json()["detail"]

