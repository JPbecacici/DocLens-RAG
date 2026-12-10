from typing import Literal
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    api_key_configured: bool
    chat_model: str
    embedding_model: str
    documents_count: int
    chunks_count: int


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    file_type: str
    page_count: int
    chunk_count: int
    size_bytes: int
    uploaded_at: str


class Citation(BaseModel):
    index: int
    chunk_id: str
    doc_id: str
    filename: str
    page: int
    chunk_index: int
    excerpt: str
    content: str
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rrf_score: float
    search_sources: list[str] = Field(default_factory=list)


class TraceStep(BaseModel):
    step: str
    label: str
    detail: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=15)
    doc_ids: list[str] | None = None


class ChatResponse(BaseModel):
    answer: str
    rewritten_query: str
    is_grounded: bool
    citations: list[Citation]
    trace: list[TraceStep]
    latency_ms: float


class EvalCaseResult(BaseModel):
    id: str
    question: str
    expected_sources: list[str]
    retrieved_sources: list[str]
    recall_at_k: float
    faithfulness: float
    answer_relevance: float
    abstention_passed: bool | None = None
    is_grounded: bool
    latency_ms: float
    answer_preview: str


class EvalReport(BaseModel):
    run_at: str
    model: str
    embedding_model: str
    total_cases: int
    avg_recall_at_k: float
    avg_faithfulness: float
    avg_answer_relevance: float
    abstention_accuracy: float
    avg_latency_ms: float
    cases: list[EvalCaseResult]
