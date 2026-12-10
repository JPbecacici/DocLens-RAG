from langchain_core.documents import Document

from app.config import Settings
from app.schemas import DocumentInfo
from app.services.hybrid_retriever import HybridRetriever, normalize_tokenize
from tests.conftest import FakeEmbeddings, InMemoryVectorStore


def _make_doc(doc_id: str, filename: str, chunks_text: list[str]) -> tuple[DocumentInfo, list[Document]]:
    info = DocumentInfo(
        doc_id=doc_id,
        filename=filename,
        file_type="md",
        page_count=1,
        chunk_count=len(chunks_text),
        size_bytes=sum(len(t) for t in chunks_text),
        uploaded_at="2026-12-10T10:00:00+00:00",
    )
    docs = [
        Document(
            page_content=text,
            metadata={
                "doc_id": doc_id,
                "filename": filename,
                "page": 1,
                "chunk_index": idx,
                "chunk_id": f"{doc_id}::chunk_{idx}",
            },
        )
        for idx, text in enumerate(chunks_text)
    ]
    return info, docs


def test_normalize_tokenize_removes_accents_and_case() -> None:
    tokens = normalize_tokenize("Política de Comunicação: POL-RH-2026-04 e 99,95%")
    assert "politica" in tokens
    assert "comunicacao" in tokens
    assert "pol" in tokens
    assert "2026" in tokens
    assert "99" in tokens


def test_hybrid_search_fuses_dense_and_bm25_with_rrf(fake_retriever: HybridRetriever) -> None:
    info1, docs1 = _make_doc(
        "d1",
        "politica.md",
        [
            "Código POL-RH-2026-04 define auxílio home office de R$ 350,00 mensais.",
            "O horário core obrigatório é das 10h00 às 16h00 BRT.",
        ],
    )
    info2, docs2 = _make_doc(
        "d2",
        "arquitetura.md",
        [
            "O circuit breaker abre após 5 falhas consecutivas em 30 segundos.",
            "Eventos falhos vão para a fila dlq-orders-v2.",
        ],
    )
    fake_retriever.add_document(info1, docs1)
    fake_retriever.add_document(info2, docs2)

    assert fake_retriever.chunk_count() == 4

    hits = fake_retriever.search("Qual o código POL-RH-2026-04 do auxílio home office?", top_k=3)
    assert len(hits) >= 1
    assert hits[0]["chunk_id"] == "d1::chunk_0"
    assert "bm25" in hits[0]["search_sources"]
    assert "dense" in hits[0]["search_sources"]
    assert hits[0]["rrf_score"] > 0


def test_filter_by_doc_ids_and_delete(test_settings: Settings, fake_embeddings: FakeEmbeddings) -> None:
    store = InMemoryVectorStore(fake_embeddings)
    retriever = HybridRetriever(test_settings, lambda: fake_embeddings, vector_store=store)

    info1, docs1 = _make_doc("d1", "politica.md", ["Auxílio home office R$ 350,00."])
    info2, docs2 = _make_doc("d2", "arquitetura.md", ["SLA mensal de 99,95% com circuit breaker."])
    retriever.add_document(info1, docs1)
    retriever.add_document(info2, docs2)

    filtered = retriever.search("home office SLA", top_k=5, doc_ids=["d2"])
    assert all(hit["doc_id"] == "d2" for hit in filtered)

    assert retriever.delete_document("d1") is True
    assert retriever.delete_document("inexistente") is False
    assert retriever.chunk_count() == 1
    assert [d.doc_id for d in retriever.list_documents()] == ["d2"]

    # Reload from persisted manifest.json
    reloaded = HybridRetriever(test_settings, lambda: fake_embeddings, vector_store=store)
    assert reloaded.chunk_count() == 1
    assert [d.doc_id for d in reloaded.list_documents()] == ["d2"]
