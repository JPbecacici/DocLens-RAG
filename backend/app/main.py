from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import Settings, get_settings
from app.evaluation.evaluator import RAGEvaluator
from app.services.hybrid_retriever import HybridRetriever
from app.services.llm import get_embeddings
from app.services.rag_graph import RAGService


def create_app(
    settings: Settings | None = None,
    retriever: HybridRetriever | None = None,
    rag_service: RAGService | None = None,
    evaluator: RAGEvaluator | None = None,
) -> FastAPI:
    """Create and configure the DocLens RAG FastAPI application."""
    resolved_settings = settings or get_settings()
    resolved_retriever = retriever or HybridRetriever(
        settings=resolved_settings,
        embeddings_factory=lambda: get_embeddings(resolved_settings),
    )
    resolved_rag = rag_service or RAGService(
        settings=resolved_settings,
        retriever=resolved_retriever,
    )
    resolved_eval = evaluator or RAGEvaluator(
        settings=resolved_settings,
        rag_service=resolved_rag,
    )

    application = FastAPI(
        title="DocLens RAG API",
        version="1.0.0",
        description="Assistente de Documentos com Busca Híbrida (Chroma + BM25 RRF), LangGraph e Gemini.",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.state.settings = resolved_settings
    application.state.retriever = resolved_retriever
    application.state.rag_service = resolved_rag
    application.state.evaluator = resolved_eval

    application.include_router(router)
    return application


app = create_app()
