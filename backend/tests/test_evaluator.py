import asyncio
from pathlib import Path
from langchain_core.documents import Document

from app.config import Settings
from app.evaluation.evaluator import RAGEvaluator
from app.schemas import DocumentInfo
from app.services.hybrid_retriever import HybridRetriever
from app.services.rag_graph import RAGService
from tests.conftest import FakeChatLLM, FakeEmbeddings, InMemoryVectorStore


def test_evaluator_runs_and_persists_report(test_settings: Settings, tmp_path: Path) -> None:
    emb = FakeEmbeddings()
    store = InMemoryVectorStore(emb)
    retriever = HybridRetriever(test_settings, lambda: emb, vector_store=store)

    info = DocumentInfo(
        doc_id="d1",
        filename="politica_trabalho_remoto.md",
        file_type="md",
        page_count=1,
        chunk_count=1,
        size_bytes=100,
        uploaded_at="2026-12-10T10:00:00+00:00",
    )
    retriever.add_document(
        info,
        [
            Document(
                page_content="POL-RH-2026-04 auxílio home office R$ 350,00 horário core 10h00 às 16h00.",
                metadata={
                    "doc_id": "d1",
                    "filename": "politica_trabalho_remoto.md",
                    "page": 1,
                    "chunk_index": 0,
                    "chunk_id": "d1::chunk_0",
                },
            )
        ],
    )

    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(
        """[
          {
            "id": "case-1",
            "question": "Qual o código POL-RH-2026-04 e auxílio home office?",
            "expected_sources": ["politica_trabalho_remoto.md"],
            "expected_keywords": ["350"],
            "should_refuse": false
          },
          {
            "id": "case-2",
            "question": "Qual o plano de stock options?",
            "expected_sources": [],
            "expected_keywords": [],
            "should_refuse": true
          }
        ]""",
        encoding="utf-8",
    )

    # First verify grounded case + abstention case via evaluator
    llm = FakeChatLLM(grounded=True)
    rag_service = RAGService(settings=test_settings, retriever=retriever, llm_factory=lambda: llm)
    evaluator = RAGEvaluator(
        settings=test_settings,
        rag_service=rag_service,
        llm_factory=lambda: llm,
        dataset_path=dataset_path,
    )

    report = asyncio.run(evaluator.run())
    assert report.total_cases == 2
    assert report.cases[0].recall_at_k == 1.0
    assert report.cases[0].faithfulness >= 0.9
    assert report.cases[1].abstention_passed is False  # FakeChatLLM was fixed to grounded=True
    assert evaluator.report_path.exists()
    assert evaluator.load_latest() is not None
