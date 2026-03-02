from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_predict():
    payload = {"features": [0.1] * 20, "request_id": "t1"}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert "label" in data
    assert "score" in data
    assert 0.0 <= data["score"] <= 1.0