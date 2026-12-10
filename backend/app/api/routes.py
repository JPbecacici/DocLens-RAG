import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from fastapi import APIRouter, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse

from app.config import PROJECT_ROOT
from app.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentInfo,
    EvalReport,
    HealthResponse,
)
from app.services.ingestion import (
    EmptyDocumentError,
    UnsupportedFileTypeError,
    parse_file_to_documents,
    split_documents,
)
from app.services.llm import APIKeyMissingError


MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB

router = APIRouter(prefix="/api", tags=["DocLens RAG"])


def _get_deps(request: Request):
    state = request.app.state
    return state.settings, state.retriever, state.rag_service, state.evaluator


def _index_file_path(settings, retriever, file_path: Path, filename: str, doc_id: str) -> DocumentInfo:
    docs, page_count = parse_file_to_documents(file_path, doc_id=doc_id, filename=filename)
    chunks = split_documents(
        docs,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    info = DocumentInfo(
        doc_id=doc_id,
        filename=filename,
        file_type=Path(filename).suffix.lower().lstrip("."),
        page_count=page_count,
        chunk_count=len(chunks),
        size_bytes=file_path.stat().st_size,
        uploaded_at=datetime.now(timezone.utc).isoformat(),
    )
    return retriever.add_document(info, chunks)


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    settings, retriever, _, _ = _get_deps(request)
    return HealthResponse(
        status="ok",
        api_key_configured=settings.is_api_key_configured,
        chat_model=settings.gemini_chat_model,
        embedding_model=settings.gemini_embedding_model,
        documents_count=len(retriever.list_documents()),
        chunks_count=retriever.chunk_count(),
    )


@router.get("/documents", response_model=list[DocumentInfo])
def list_documents(request: Request) -> list[DocumentInfo]:
    _, retriever, _, _ = _get_deps(request)
    return retriever.list_documents()


@router.post("/documents/upload", response_model=DocumentInfo)
async def upload_document(request: Request, file: UploadFile) -> DocumentInfo:
    settings, retriever, _, _ = _get_deps(request)
    filename = Path(file.filename or "documento.txt").name
    raw = await file.read()

    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Arquivo excede o limite de 20 MB.",
        )

    doc_id = uuid.uuid4().hex[:12]
    target_path = retriever.uploads_dir / f"{doc_id}_{filename}"
    target_path.write_bytes(raw)

    try:
        return _index_file_path(settings, retriever, target_path, filename, doc_id)
    except (UnsupportedFileTypeError, EmptyDocumentError) as exc:
        target_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except APIKeyMissingError as exc:
        target_path.unlink(missing_ok=True)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        target_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Erro ao indexar documento: {exc}") from exc


@router.post("/documents/load-samples", response_model=list[DocumentInfo])
def load_sample_documents(request: Request) -> list[DocumentInfo]:
    settings, retriever, _, _ = _get_deps(request)
    sample_dir = PROJECT_ROOT / "sample_docs"
    if not sample_dir.exists():
        raise HTTPException(status_code=404, detail="Diretório sample_docs não encontrado.")

    loaded: list[DocumentInfo] = []
    for sample_file in sorted(sample_dir.glob("*.md")):
        if retriever.has_filename(sample_file.name):
            continue
        doc_id = uuid.uuid4().hex[:12]
        target_path = retriever.uploads_dir / f"{doc_id}_{sample_file.name}"
        target_path.write_bytes(sample_file.read_bytes())
        try:
            info = _index_file_path(settings, retriever, target_path, sample_file.name, doc_id)
            loaded.append(info)
        except APIKeyMissingError as exc:
            target_path.unlink(missing_ok=True)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            target_path.unlink(missing_ok=True)
            raise HTTPException(status_code=500, detail=f"Erro ao indexar exemplo: {exc}") from exc

    return retriever.list_documents()


@router.delete("/documents/{doc_id}")
def delete_document(request: Request, doc_id: str) -> dict[str, str]:
    _, retriever, _, _ = _get_deps(request)
    deleted = retriever.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Documento não encontrado.")
    return {"status": "deleted", "doc_id": doc_id}


@router.post("/chat", response_model=ChatResponse)
async def chat_sync(request: Request, body: ChatRequest) -> ChatResponse:
    _, _, rag_service, _ = _get_deps(request)
    try:
        return await rag_service.aquery(
            question=body.question,
            top_k=body.top_k,
            doc_ids=body.doc_ids,
        )
    except APIKeyMissingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erro ao processar consulta: {exc}") from exc


@router.post("/chat/stream")
async def chat_stream(request: Request, body: ChatRequest) -> StreamingResponse:
    _, _, rag_service, _ = _get_deps(request)

    async def event_generator():
        try:
            async for event in rag_service.astream_query(
                question=body.question,
                top_k=body.top_k,
                doc_ids=body.doc_ids,
            ):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except APIKeyMissingError as exc:
            err = {"type": "error", "message": str(exc)}
            yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"
        except Exception as exc:
            err = {"type": "error", "message": f"Erro ao processar consulta: {exc}"}
            yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/evaluation/latest", response_model=EvalReport | None)
def get_latest_evaluation(request: Request) -> EvalReport | None:
    _, _, _, evaluator = _get_deps(request)
    return evaluator.load_latest()


@router.post("/evaluation/run", response_model=EvalReport)
async def run_evaluation(request: Request) -> EvalReport:
    _, _, _, evaluator = _get_deps(request)
    try:
        return await evaluator.run()
    except APIKeyMissingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erro ao executar avaliação: {exc}") from exc
