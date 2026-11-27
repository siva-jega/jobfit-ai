import os

os.environ.setdefault("JOBFIT_EMBEDDINGS", "tfidf")

from fastapi.testclient import TestClient  # noqa: E402

from jobfit.api import app  # noqa: E402

client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_extract():
    body = client.post("/extract", json={"text": "LangGraph agents on k8s"}).json()
    assert {"LangGraph", "Kubernetes"} <= {s["name"] for s in body["skills"]}


def test_match():
    body = client.post(
        "/match",
        json={"resume_text": "Python and FastAPI", "job_text": "Requirements: Python, FastAPI, Pinecone."},
    ).json()
    assert body["missing_must"] == ["Pinecone"]
    assert 0 <= body["score"] <= 100


def test_validation_error_on_empty_text():
    assert client.post("/extract", json={"text": ""}).status_code == 422
