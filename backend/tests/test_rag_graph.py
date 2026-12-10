import asyncio
from langchain_core.documents import Document

from app.config import Settings
from app.schemas import DocumentInfo
from app.services.hybrid_retriever import HybridRetriever
from app.services.llm import get_chat_model, get_fast_model
from app.services.rag_graph import RAGService
from tests.conftest import FakeChatLLM, FakeEmbeddings, InMemoryVectorStore


def _seed_retriever(settings: Settings) -> HybridRetriever:
    emb = FakeEmbeddings()
    store = InMemoryVectorStore(emb)
    retriever = HybridRetriever(settings, lambda: emb, vector_store=store)
    info = DocumentInfo(
        doc_id="d1",
        filename="politica_trabalho_remoto.md",
        file_type="md",
        page_count=1,
        chunk_count=2,
        size_bytes=200,
        uploaded_at="2026-12-10T10:00:00+00:00",
    )
    docs = [
        Document(
            page_content="Auxílio Home Office Mensal de R$ 350,00 para despesas domésticas.",
            metadata={
                "doc_id": "d1",
                "filename": "politica_trabalho_remoto.md",
                "page": 1,
                "chunk_index": 0,
                "chunk_id": "d1::chunk_0",
            },
        ),
        Document(
            page_content="Horário core obrigatório das 10h00 às 16h00 BRT.",
            metadata={
                "doc_id": "d1",
                "filename": "politica_trabalho_remoto.md",
                "page": 1,
                "chunk_index": 1,
                "chunk_id": "d1::chunk_1",
            },
        ),
    ]
    retriever.add_document(info, docs)
    return retriever


def test_rag_query_grounded_with_citations(test_settings: Settings) -> None:
    retriever = _seed_retriever(test_settings)
    llm = FakeChatLLM(grounded=True)
    service = RAGService(settings=test_settings, retriever=retriever, llm_factory=lambda: llm)

    response = asyncio.run(service.aquery("Qual o valor do auxílio home office?"))
    assert response.is_grounded is True
    assert "350,00" in response.answer
    assert len(response.citations) >= 1
    assert response.citations[0].filename == "politica_trabalho_remoto.md"
    assert [s.step for s in response.trace] == [
        "rewrite_query",
        "hybrid_retrieve",
        "grade_context",
        "generate",
    ]


def test_rag_query_insufficient_evidence_refuses_cleanly(test_settings: Settings) -> None:
    retriever = _seed_retriever(test_settings)
    llm = FakeChatLLM(grounded=False)
    service = RAGService(settings=test_settings, retriever=retriever, llm_factory=lambda: llm)

    response = asyncio.run(service.aquery("Qual é o plano de stock options?"))
    assert response.is_grounded is False
    assert "não contêm evidências suficientes" in response.answer.lower()
    assert response.trace[-1].step == "insufficient_evidence"


def test_rag_stream_emits_steps_citations_tokens_without_json_leak(test_settings: Settings) -> None:
    retriever = _seed_retriever(test_settings)
    llm = FakeChatLLM(grounded=True, answer_text="Resposta fiel [1] confirmada.")
    service = RAGService(settings=test_settings, retriever=retriever, llm_factory=lambda: llm)

    async def collect() -> list[dict]:
        events = []
        async for ev in service.astream_query("Qual o auxílio home office?"):
            events.append(ev)
        return events

    events = asyncio.run(collect())
    event_types = [ev["type"] for ev in events]
    assert "step" in event_types
    assert "citations" in event_types
    assert "token" in event_types
    assert event_types[-1] == "done"

    token_text = "".join(ev["text"] for ev in events if ev["type"] == "token")
    assert token_text == "Resposta fiel [1] confirmada."
    assert "rewritten_query" not in token_text


def test_rag_service_routes_aux_nodes_to_fast_model(test_settings: Settings) -> None:
    retriever = _seed_retriever(test_settings)
    main_calls: list[str] = []
    fast_calls: list[str] = []

    class TrackingLLM(FakeChatLLM):
        def __init__(self, bucket: list[str], label: str) -> None:
            super().__init__(grounded=True, answer_text="Resposta principal [1].")
            self._bucket = bucket
            self._label = label

        def with_structured_output(self, schema: type):
            self._bucket.append(f"{self._label}:structured:{schema.__name__}")
            return super().with_structured_output(schema)

        async def ainvoke(self, messages, **kwargs):
            self._bucket.append(f"{self._label}:ainvoke")
            return await super().ainvoke(messages, **kwargs)

    service = RAGService(
        settings=test_settings,
        retriever=retriever,
        llm_factory=lambda: TrackingLLM(main_calls, "main"),
        fast_llm_factory=lambda: TrackingLLM(fast_calls, "fast"),
    )

    response = asyncio.run(service.aquery("Qual o auxílio home office?"))
    assert response.is_grounded is True
    assert fast_calls == [
        "fast:structured:QueryRewriteOutput",
        "fast:structured:ContextGradeOutput",
    ]
    assert main_calls == ["main:ainvoke"]


def test_llm_factories_configure_models_and_thinking_levels(test_settings: Settings) -> None:
    chat_llm = get_chat_model(test_settings)
    fast_llm = get_fast_model(test_settings)

    assert chat_llm.model == "gemini-4-hydrogen"
    assert chat_llm.reasoning_effort == "low"
    assert fast_llm.model == "gemini-3.5-flash-lite"
    assert fast_llm.reasoning_effort == "minimal"
