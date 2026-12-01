from fastapi.testclient import TestClient

from backend.main import app


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_validates_short_text():
    with TestClient(app) as client:
        response = client.post("/predict", json={"text": "too short"})
    assert response.status_code == 422


def test_history_detail_returns_not_found_for_unknown_analysis():
    with TestClient(app) as client:
        response = client.get("/history/999999999")
    assert response.status_code == 404

