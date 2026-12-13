import pymupdf
from fastapi.testclient import TestClient

from app.policy_reader import app


def test_private_reader_requires_service_key_and_cites_only_submitted_pdf(monkeypatch):
    key = "a-test-token-that-is-not-used-outside-fixtures"
    monkeypatch.setenv("POLICYLENS_BRIDGE_TOKEN", key)
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text(
            (60, 60), "The insured vehicle must have a valid registration certificate."
        )
        pdf.new_page().insert_text((60, 60), "The theft deductible is INR 2,500 per claim.")
        data = pdf.tobytes()
    with TestClient(app) as client:
        payload = {
            "data": {"question": "What is the theft deductible?"},
            "files": {"bond": ("fixture.pdf", data)},
        }
        assert client.post("/policy/ask", **payload).status_code == 401
        response = client.post("/policy/ask", headers={"Authorization": f"Bearer {key}"}, **payload)
        assert response.status_code == 200
        assert response.json() == {
            "answerable": True,
            "citations": [
                {"page": 2, "quote": "The theft deductible is INR 2,500 per claim."},
            ],
        }
        response = client.post(
            "/policy/ask",
            headers={"Authorization": f"Bearer {key}"},
            data={"question": "Does it include earthquake coverage?"},
            files=payload["files"],
        )
        assert response.json() == {"answerable": False, "citations": []}
        assert (
            client.get("/documents", headers={"Authorization": f"Bearer {key}"}).status_code == 404
        )
