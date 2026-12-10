import time
from typing import Any, AsyncIterator, Callable, Literal, TypedDict
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.config import Settings
from app.schemas import ChatResponse, Citation, TraceStep
from app.services.hybrid_retriever import HybridRetriever
from app.services.llm import extract_text, get_chat_model, get_fast_model


class QueryRewriteOutput(BaseModel):
    rewritten_query: str = Field(
        description="Consulta técnica clara e expandida com termos-chave para busca vetorial e BM25."
    )


class ContextGradeOutput(BaseModel):
    is_grounded: bool = Field(
        description="True somente se os trechos contiverem evidência concreta para responder à pergunta."
    )
    relevant_indices: list[int] = Field(
        default_factory=list,
        description="Índices (base 1) dos trechos realmente úteis para fundamentar a resposta.",
    )
    reason: str = Field(
        description="Justificativa curta sobre a suficiência ou ausência de evidência."
    )


class RAGState(TypedDict):
    question: str
    top_k: int
    doc_ids: list[str] | None
    rewritten_query: str
    retrieved_chunks: list[dict[str, Any]]
    graded_chunks: list[dict[str, Any]]
    is_grounded: bool
    grading_reason: str
    answer: str
    citations: list[dict[str, Any]]
    trace: list[dict[str, str]]


INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Os documentos indexados não contêm evidências suficientes para responder a essa "
    "pergunta com segurança. Para evitar alucinações, não vou extrapolar informações "
    "que não constam nas fontes carregadas."
)


def _build_citations(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    citations: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunks, start=1):
        content = str(chunk["content"])
        excerpt = content if len(content) <= 220 else content[:217].rstrip() + "..."
        citations.append(
            {
                "index": idx,
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "filename": chunk["filename"],
                "page": chunk["page"],
                "chunk_index": chunk["chunk_index"],
                "excerpt": excerpt,
                "content": content,
                "dense_rank": chunk.get("dense_rank"),
                "sparse_rank": chunk.get("sparse_rank"),
                "rrf_score": float(chunk.get("rrf_score", 0.0)),
                "search_sources": list(chunk.get("search_sources", [])),
            }
        )
    return citations


def _build_generation_messages(question: str, chunks: list[dict[str, Any]]) -> list[dict[str, str]]:
    context_blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        context_blocks.append(
            f"[{idx}] Arquivo: {chunk['filename']} (pág. {chunk['page']}, chunk #{chunk['chunk_index'] + 1})\n"
            f"{chunk['content']}"
        )
    context_text = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "Você é o DocLens RAG, um assistente técnico de análise documental em português do Brasil.\n"
        "Regras estritas:\n"
        "1. Responda exclusivamente com base nos trechos numerados [1], [2], ... fornecidos no contexto.\n"
        "2. Sempre cite a fonte exata inline usando [n] ao afirmar valores, códigos, prazos ou regras.\n"
        "3. Nunca invente informações ausentes do contexto. Se algum detalhe não estiver nos trechos, diga explicitamente.\n"
        "4. Seja claro, objetivo e bem estruturado."
    )
    user_prompt = (
        f"Pergunta do usuário:\n{question}\n\n"
        f"Trechos recuperados:\n{context_text}\n\n"
        "Elabore uma resposta completa em português do Brasil citando as fontes com [n]."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


class RAGService:
    """LangGraph-orchestrated Agentic Hybrid RAG service."""

    def __init__(
        self,
        settings: Settings,
        retriever: HybridRetriever,
        llm_factory: Callable[[], Any] | None = None,
        fast_llm_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self._llm_factory = llm_factory or (lambda: get_chat_model(settings, temperature=0.1))
        self._fast_llm_factory = (
            fast_llm_factory
            or llm_factory
            or (lambda: get_fast_model(settings, temperature=0.0))
        )
        self._prep_graph = self._compile_prep_graph()
        self._full_graph = self._compile_full_graph()

    def _get_llm(self) -> Any:
        return self._llm_factory()

    def _get_fast_llm(self) -> Any:
        return self._fast_llm_factory()

    async def _node_rewrite_query(self, state: RAGState) -> dict[str, Any]:
        question = state["question"].strip()
        llm = self._get_fast_llm()
        rewritten = question
        prompt = (
            "Reescreva a pergunta abaixo para maximizar a recuperação em busca híbrida "
            "(vetorial + palavras-chave BM25) em documentos técnicos e corporativos em português.\n"
            "Mantenha códigos exatos, siglas, valores e termos específicos sem inventar fatos.\n\n"
            f"Pergunta original: {question}"
        )
        try:
            structured = llm.with_structured_output(QueryRewriteOutput)
            result = await structured.ainvoke([{"role": "user", "content": prompt}])
            candidate = (result.rewritten_query or "").strip()
            if candidate:
                rewritten = candidate
        except Exception:
            rewritten = question

        trace = list(state.get("trace", []))
        trace.append(
            {
                "step": "rewrite_query",
                "label": "Reescrevendo consulta",
                "detail": f"Consulta otimizada: {rewritten}",
            }
        )
        return {"rewritten_query": rewritten, "trace": trace}

    async def _node_hybrid_retrieve(self, state: RAGState) -> dict[str, Any]:
        query = state.get("rewritten_query") or state["question"]
        chunks = self.retriever.search(
            query=query,
            top_k=state["top_k"],
            doc_ids=state.get("doc_ids"),
        )
        dense_count = sum(1 for c in chunks if "dense" in c.get("search_sources", []))
        bm25_count = sum(1 for c in chunks if "bm25" in c.get("search_sources", []))

        trace = list(state.get("trace", []))
        trace.append(
            {
                "step": "hybrid_retrieve",
                "label": "Busca híbrida (Chroma + BM25)",
                "detail": f"{len(chunks)} trecho(s) via RRF ({dense_count} vetoriais, {bm25_count} BM25).",
            }
        )
        return {"retrieved_chunks": chunks, "trace": trace}

    async def _node_grade_context(self, state: RAGState) -> dict[str, Any]:
        chunks = state.get("retrieved_chunks", [])
        trace = list(state.get("trace", []))

        if not chunks:
            trace.append(
                {
                    "step": "grade_context",
                    "label": "Validando evidências",
                    "detail": "Nenhum trecho encontrado nos documentos indexados.",
                }
            )
            return {
                "graded_chunks": [],
                "is_grounded": False,
                "grading_reason": "Sem trechos recuperados.",
                "trace": trace,
            }

        llm = self._get_fast_llm()
        formatted = "\n\n".join(
            f"[{idx}] ({chunk['filename']}, pág. {chunk['page']}): {chunk['content']}"
            for idx, chunk in enumerate(chunks, start=1)
        )
        prompt = (
            "Avalie se os trechos recuperados contêm evidências concretas para responder "
            "à pergunta sem suposições ou alucinações.\n"
            "Se os trechos tratarem de outro assunto e não responderem à pergunta, defina is_grounded=False.\n\n"
            f"Pergunta: {state['question']}\n\n"
            f"Trechos:\n{formatted}"
        )

        is_grounded = True
        relevant_chunks = chunks
        reason = "Trechos compatíveis com a pergunta."
        try:
            structured = llm.with_structured_output(ContextGradeOutput)
            grade = await structured.ainvoke([{"role": "user", "content": prompt}])
            is_grounded = bool(grade.is_grounded)
            reason = (grade.reason or reason).strip()
            valid_indices = [
                idx for idx in grade.relevant_indices if 1 <= idx <= len(chunks)
            ]
            if is_grounded and valid_indices:
                relevant_chunks = [chunks[idx - 1] for idx in valid_indices]
            elif not is_grounded:
                relevant_chunks = []
        except Exception:
            is_grounded = True
            relevant_chunks = chunks

        trace.append(
            {
                "step": "grade_context",
                "label": "Validando evidências",
                "detail": (
                    f"{len(relevant_chunks)} trecho(s) aprovado(s): {reason}"
                    if is_grounded
                    else f"Evidência insuficiente: {reason}"
                ),
            }
        )
        return {
            "graded_chunks": relevant_chunks,
            "is_grounded": is_grounded,
            "grading_reason": reason,
            "citations": _build_citations(relevant_chunks if is_grounded else []),
            "trace": trace,
        }

    @staticmethod
    def _route_after_grade(state: RAGState) -> Literal["generate", "insufficient_evidence"]:
        if state.get("is_grounded") and state.get("graded_chunks"):
            return "generate"
        return "insufficient_evidence"

    async def _node_generate(self, state: RAGState) -> dict[str, Any]:
        llm = self._get_llm()
        graded = state["graded_chunks"]
        messages = _build_generation_messages(state["question"], graded)
        response = await llm.ainvoke(messages)
        answer = extract_text(response).strip()

        trace = list(state.get("trace", []))
        trace.append(
            {
                "step": "generate",
                "label": "Gerando resposta citada",
                "detail": f"Resposta gerada com {len(graded)} fonte(s).",
            }
        )
        return {
            "answer": answer,
            "citations": _build_citations(graded),
            "trace": trace,
        }

    async def _node_insufficient_evidence(self, state: RAGState) -> dict[str, Any]:
        trace = list(state.get("trace", []))
        trace.append(
            {
                "step": "insufficient_evidence",
                "label": "Proteção anti-alucinação",
                "detail": "Resposta recusada por ausência de evidência suficiente.",
            }
        )
        return {
            "answer": INSUFFICIENT_EVIDENCE_MESSAGE,
            "citations": [],
            "trace": trace,
        }

    def _compile_prep_graph(self):
        graph = StateGraph(RAGState)
        graph.add_node("rewrite_query", self._node_rewrite_query)
        graph.add_node("hybrid_retrieve", self._node_hybrid_retrieve)
        graph.add_node("grade_context", self._node_grade_context)
        graph.add_edge(START, "rewrite_query")
        graph.add_edge("rewrite_query", "hybrid_retrieve")
        graph.add_edge("hybrid_retrieve", "grade_context")
        graph.add_edge("grade_context", END)
        return graph.compile()

    def _compile_full_graph(self):
        graph = StateGraph(RAGState)
        graph.add_node("rewrite_query", self._node_rewrite_query)
        graph.add_node("hybrid_retrieve", self._node_hybrid_retrieve)
        graph.add_node("grade_context", self._node_grade_context)
        graph.add_node("generate", self._node_generate)
        graph.add_node("insufficient_evidence", self._node_insufficient_evidence)

        graph.add_edge(START, "rewrite_query")
        graph.add_edge("rewrite_query", "hybrid_retrieve")
        graph.add_edge("hybrid_retrieve", "grade_context")
        graph.add_conditional_edges(
            "grade_context",
            self._route_after_grade,
            {
                "generate": "generate",
                "insufficient_evidence": "insufficient_evidence",
            },
        )
        graph.add_edge("generate", END)
        graph.add_edge("insufficient_evidence", END)
        return graph.compile()

    def _initial_state(
        self,
        question: str,
        top_k: int | None,
        doc_ids: list[str] | None,
    ) -> RAGState:
        return {
            "question": question,
            "top_k": top_k or self.settings.retrieval_top_k,
            "doc_ids": doc_ids if doc_ids else None,
            "rewritten_query": question,
            "retrieved_chunks": [],
            "graded_chunks": [],
            "is_grounded": False,
            "grading_reason": "",
            "answer": "",
            "citations": [],
            "trace": [],
        }

    async def aquery(
        self,
        question: str,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
    ) -> ChatResponse:
        """Execute full LangGraph RAG pipeline and return structured response."""
        started = time.perf_counter()
        final_state = await self._full_graph.ainvoke(
            self._initial_state(question, top_k, doc_ids)
        )
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        return ChatResponse(
            answer=final_state["answer"],
            rewritten_query=final_state["rewritten_query"],
            is_grounded=bool(final_state["is_grounded"]),
            citations=[Citation(**c) for c in final_state.get("citations", [])],
            trace=[TraceStep(**t) for t in final_state.get("trace", [])],
            latency_ms=latency_ms,
        )

    async def astream_query(
        self,
        question: str,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream LangGraph pipeline steps, citations, and live answer tokens as SSE-ready dicts."""
        started = time.perf_counter()
        state = self._initial_state(question, top_k, doc_ids)

        async for chunk in self._prep_graph.astream(
            state,
            stream_mode="updates",
            version="v2",
        ):
            data = chunk.get("data", {})
            for node_update in data.values():
                if not isinstance(node_update, dict):
                    continue
                state.update(node_update)
                trace_list = node_update.get("trace", [])
                if trace_list:
                    latest_step = trace_list[-1]
                    yield {"type": "step", **latest_step}

        citations = state.get("citations", [])
        yield {"type": "citations", "citations": citations}

        if state.get("is_grounded") and state.get("graded_chunks"):
            step_gen = {
                "step": "generate",
                "label": "Gerando resposta citada",
                "detail": f"Transmitindo resposta com {len(citations)} fonte(s).",
            }
            yield {"type": "step", **step_gen}
            state["trace"] = [*state.get("trace", []), step_gen]

            llm = self._get_llm()
            messages = _build_generation_messages(state["question"], state["graded_chunks"])
            async for token_chunk in llm.astream(messages):
                text = extract_text(token_chunk)
                if text:
                    yield {"type": "token", "text": text}
        else:
            step_refuse = {
                "step": "insufficient_evidence",
                "label": "Proteção anti-alucinação",
                "detail": "Resposta recusada por ausência de evidência suficiente.",
            }
            yield {"type": "step", **step_refuse}
            state["trace"] = [*state.get("trace", []), step_refuse]
            yield {"type": "token", "text": INSUFFICIENT_EVIDENCE_MESSAGE}

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        yield {
            "type": "done",
            "is_grounded": bool(state.get("is_grounded")),
            "rewritten_query": state.get("rewritten_query", question),
            "latency_ms": latency_ms,
            "trace": state.get("trace", []),
        }
