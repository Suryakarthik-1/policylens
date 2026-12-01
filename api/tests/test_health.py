from fastapi.testclient import TestClient

from app.main import app


def test_healthz_returns_ok() -> None:
    resp = TestClient(app).get("/healthz")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
