from fastapi.testclient import TestClient

from knowledgeflow_rag.main import app


def test_health_endpoint() -> None:
    client = TestClient(app)
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_index_page_is_served() -> None:
    client = TestClient(app)
    response = client.get("/")

    assert response.status_code == 200
    assert "KnowledgeFlow — RAG" in response.text  # Notez le tiret long "—"