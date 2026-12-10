import hashlib
import math
from pathlib import Path
from typing import Any
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, AIMessageChunk
import pytest

from app.config import Settings
from app.services.hybrid_retriever import HybridRetriever, normalize_tokenize


class FakeEmbeddings(Embeddings):
    """Deterministic hash-based unit-vector embeddings for offline tests."""

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = normalize_tokenize(text) or ["_empty_"]
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dim
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class InMemoryVectorStore:
    """In-memory vector store implementing Chroma-compatible search/add/delete interface."""

    def __init__(self, embeddings: Embeddings) -> None:
        self.embeddings = embeddings
        self._items: dict[str, tuple[Document, list[float]]] = {}

    def add_documents(self, documents: list[Document], ids: list[str] | None = None) -> list[str]:
        doc_ids = ids or [str(doc.metadata.get("chunk_id", idx)) for idx, doc in enumerate(documents)]
        vectors = self.embeddings.embed_documents([d.page_content for d in documents])
        for cid, doc, vec in zip(doc_ids, documents, vectors):
            self._items[cid] = (doc, vec)
        return doc_ids

    def delete(self, ids: list[str] | None = None) -> None:
        if not ids:
            return
        for cid in ids:
            self._items.pop(cid, None)

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: dict[str, Any] | None = None,
    ) -> list[Document]:
        qvec = self.embeddings.embed_query(query)
        allowed_doc_ids: set[str] | None = None
        if filter and "doc_id" in filter and isinstance(filter["doc_id"], dict):
            allowed_doc_ids = set(filter["doc_id"].get("$in", []))

        scored: list[tuple[float, Document]] = []
        for doc, vec in self._items.values():
            if allowed_doc_ids is not None and str(doc.metadata.get("doc_id")) not in allowed_doc_ids:
                continue
            sim = sum(a * b for a, b in zip(qvec, vec))
            scored.append((sim, doc))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [doc for _, doc in scored[:k]]


class _StructuredRunnable:
    def __init__(self, schema: type, grounded: bool) -> None:
        self.schema = schema
        self.grounded = grounded

    async def ainvoke(self, messages: Any, **kwargs: Any) -> Any:
        name = self.schema.__name__
        text_payload = str(messages)
        if name == "QueryRewriteOutput":
            # Extract user question heuristically
            return self.schema(rewritten_query=self._extract_query(text_payload))
        if name == "ContextGradeOutput":
            if not self.grounded:
                return self.schema(
                    is_grounded=False,
                    relevant_indices=[],
                    reason="Os trechos recuperados não respondem à pergunta.",
                )
            return self.schema(
                is_grounded=True,
                relevant_indices=[1, 2, 3],
                reason="Trechos contêm evidências diretas.",
            )
        if name == "EvalJudgeOutput":
            return self.schema(
                faithfulness=0.95,
                answer_relevance=0.92,
                rationale="Resposta alinhada ao contexto recuperado.",
            )
        raise ValueError(f"Unsupported structured schema in FakeChatLLM: {name}")

    @staticmethod
    def _extract_query(payload: str) -> str:
        marker = "Pergunta original:"
        if marker in payload:
            tail = payload.split(marker, 1)[1].strip()
            first_line = tail.splitlines()[0].strip().strip("'\"")
            if first_line:
                return f"{first_line} detalhes"
        return "consulta otimizada"


class FakeChatLLM:
    """Deterministic fake chat model supporting structured output, ainvoke, and astream."""

    def __init__(self, grounded: bool = True, answer_text: str | None = None) -> None:
        self.grounded = grounded
        self.answer_text = answer_text or (
            "O auxílio home office é de R$ 350,00 mensais [1], com horário core das 10h00 às 16h00 [2]."
        )

    def with_structured_output(self, schema: type) -> _StructuredRunnable:
        return _StructuredRunnable(schema=schema, grounded=self.grounded)

    async def ainvoke(self, messages: Any, **kwargs: Any) -> AIMessage:
        return AIMessage(content=self.answer_text)

    async def astream(self, messages: Any, **kwargs: Any):
        tokens = self.answer_text.split(" ")
        for i, tok in enumerate(tokens):
            piece = tok if i == 0 else f" {tok}"
            yield AIMessageChunk(content=piece)


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        google_api_key="test-fake-key",
        data_dir=tmp_path / "data",
        chunk_size=400,
        chunk_overlap=50,
        retrieval_top_k=4,
        rrf_k=60,
    )


@pytest.fixture
def fake_embeddings() -> FakeEmbeddings:
    return FakeEmbeddings()


@pytest.fixture
def fake_retriever(test_settings: Settings, fake_embeddings: FakeEmbeddings) -> HybridRetriever:
    store = InMemoryVectorStore(fake_embeddings)
    return HybridRetriever(
        settings=test_settings,
        embeddings_factory=lambda: fake_embeddings,
        vector_store=store,
    )
