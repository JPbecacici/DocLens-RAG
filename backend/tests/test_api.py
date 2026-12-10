import json
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.hybrid_retriever import HybridRetriever
from app.services.rag_graph import RAGService
from tests.conftest import FakeChatLLM, FakeEmbeddings, InMemoryVectorStore


def _build_test_client(test_settings, api_key: str = "test-fake-key") -> TestClient:
    settings = test_settings.model_copy(update={"google_api_key": api_key})
    emb = FakeEmbeddings()
    store = InMemoryVectorStore(emb)
    retriever = HybridRetriever(settings, lambda: emb, vector_store=store)
    llm = FakeChatLLM(grounded=True)
    rag_service = RAGService(settings=settings, retriever=retriever, llm_factory=lambda: llm)
    app = create_app(settings=settings, retriever=retriever, rag_service=rag_service)
    return TestClient(app)


def test_health_and_document_lifecycle(test_settings) -> None:
    client = _build_test_client(test_settings)

    health = client.get("/api/health")
    assert health.status_code == 200
    payload = health.json()
    assert payload["status"] == "ok"
    assert payload["chat_model"] == "gemini-4-hydrogen"
    assert payload["embedding_model"] == "models/gemini-embedding-001"
    assert payload["api_key_configured"] is True

    # Reject unsupported file extension
    bad_upload = client.post(
        "/api/documents/upload",
        files={"file": ("malware.exe", b"mz", "application/octet-stream")},
    )
    assert bad_upload.status_code == 400

    # Upload valid markdown document
    ok_upload = client.post(
        "/api/documents/upload",
        files={
            "file": (
                "politica.md",
                "Auxílio home office mensal de R$ 350,00.".encode("utf-8"),
                "text/markdown",
            )
        },
    )
    assert ok_upload.status_code == 200
    doc_id = ok_upload.json()["doc_id"]

    docs_res = client.get("/api/documents")
    assert docs_res.status_code == 200
    assert len(docs_res.json()) == 1

    # Sync chat endpoint
    chat_res = client.post("/api/chat", json={"question": "Qual o auxílio home office?"})
    assert chat_res.status_code == 200
    assert chat_res.json()["is_grounded"] is True
    assert len(chat_res.json()["citations"]) >= 1

    # SSE stream chat endpoint
    stream_res = client.post("/api/chat/stream", json={"question": "Qual o auxílio home office?"})
    assert stream_res.status_code == 200
    events = [
        json.loads(line[5:].strip())
        for line in stream_res.text.splitlines()
        if line.startswith("data:")
    ]
    assert any(ev["type"] == "token" for ev in events)
    assert events[-1]["type"] == "done"

    # Delete document
    del_res = client.delete(f"/api/documents/{doc_id}")
    assert del_res.status_code == 200
    assert client.get("/api/documents").json() == []


def test_missing_api_key_returns_503_on_chat_but_200_on_health(test_settings) -> None:
    # Build real default factories with empty key
    settings = test_settings.model_copy(update={"google_api_key": "", "gemini_api_key": ""})
    app = create_app(settings=settings)
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["api_key_configured"] is False

    chat = client.post("/api/chat", json={"question": "Olá"})
    assert chat.status_code == 503
    assert "GOOGLE_API_KEY" in chat.json()["detail"]
