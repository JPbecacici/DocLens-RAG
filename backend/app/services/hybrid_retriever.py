import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Protocol
from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app.config import Settings
from app.schemas import DocumentInfo


class VectorStoreProtocol(Protocol):
    def add_documents(self, documents: list[Document], ids: list[str] | None = None) -> list[str]: ...
    def delete(self, ids: list[str] | None = None) -> None: ...
    def similarity_search(self, query: str, k: int = 4, filter: dict[str, Any] | None = None) -> list[Document]: ...


def normalize_tokenize(text: str) -> list[str]:
    """Lowercase, fold Unicode accents, and tokenize words/numbers for Portuguese & technical terms."""
    normalized = unicodedata.normalize("NFKD", text.lower())
    stripped = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    tokens = re.findall(r"[a-z0-9_]+", stripped)
    return [tok for tok in tokens if len(tok) >= 2 or tok.isdigit()]


class HybridRetriever:
    """Combines ChromaDB dense vector search and BM25 sparse search via Reciprocal Rank Fusion."""

    def __init__(
        self,
        settings: Settings,
        embeddings_factory: Callable[[], Any],
        vector_store: VectorStoreProtocol | None = None,
    ) -> None:
        self.settings = settings
        self._embeddings_factory = embeddings_factory
        self._vector_store = vector_store

        self.data_dir = settings.data_dir
        self.uploads_dir = self.data_dir / "uploads"
        self.chroma_dir = self.data_dir / "chroma_db"
        self.manifest_path = self.data_dir / "manifest.json"

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

        self._documents: dict[str, DocumentInfo] = {}
        self._chunks: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None

        self._load_manifest()
        self._rebuild_bm25()

    def _get_vector_store(self) -> VectorStoreProtocol:
        if self._vector_store is None:
            embeddings = self._embeddings_factory()
            self._vector_store = Chroma(
                collection_name="doclens_rag",
                embedding_function=embeddings,
                persist_directory=str(self.chroma_dir),
            )
        return self._vector_store

    def _load_manifest(self) -> None:
        if not self.manifest_path.exists():
            return
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self._documents = {
            item["doc_id"]: DocumentInfo(**item) for item in payload.get("documents", [])
        }
        self._chunks = payload.get("chunks", [])

    def _save_manifest(self) -> None:
        payload = {
            "documents": [doc.model_dump() for doc in self._documents.values()],
            "chunks": self._chunks,
        }
        self.manifest_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _rebuild_bm25(self) -> None:
        if not self._chunks:
            self._bm25 = None
            return
        corpus = [normalize_tokenize(chunk["content"]) or ["_empty_"] for chunk in self._chunks]
        self._bm25 = BM25Okapi(corpus)

    def list_documents(self) -> list[DocumentInfo]:
        """Return indexed documents sorted newest first."""
        return sorted(
            self._documents.values(),
            key=lambda doc: doc.uploaded_at,
            reverse=True,
        )

    def chunk_count(self) -> int:
        return len(self._chunks)

    def has_filename(self, filename: str) -> bool:
        return any(doc.filename == filename for doc in self._documents.values())

    def add_document(self, doc_info: DocumentInfo, chunks: list[Document]) -> DocumentInfo:
        """Index document chunks into ChromaDB and synchronized BM25 manifest."""
        vector_store = self._get_vector_store()
        chunk_ids = [str(chunk.metadata["chunk_id"]) for chunk in chunks]
        vector_store.add_documents(documents=chunks, ids=chunk_ids)

        stored_info = doc_info.model_copy(update={"chunk_count": len(chunks)})
        self._documents[stored_info.doc_id] = stored_info
        for chunk in chunks:
            self._chunks.append(
                {
                    "chunk_id": str(chunk.metadata["chunk_id"]),
                    "doc_id": stored_info.doc_id,
                    "filename": str(chunk.metadata.get("filename", stored_info.filename)),
                    "page": int(chunk.metadata.get("page", 1)),
                    "chunk_index": int(chunk.metadata.get("chunk_index", 0)),
                    "content": chunk.page_content,
                }
            )

        self._save_manifest()
        self._rebuild_bm25()
        return stored_info

    def delete_document(self, doc_id: str) -> bool:
        """Delete document from ChromaDB, BM25 manifest, and uploaded file storage."""
        if doc_id not in self._documents:
            return False

        chunk_ids = [c["chunk_id"] for c in self._chunks if c["doc_id"] == doc_id]
        if chunk_ids:
            # Only initialize vector store if injected or ChromaDB directory already has data
            if self._vector_store is not None or self.chroma_dir.exists():
                try:
                    vector_store = self._get_vector_store()
                    vector_store.delete(ids=chunk_ids)
                except Exception:
                    # Keep manifest cleanup resilient if vector store was not yet initialized
                    pass

        doc_info = self._documents.pop(doc_id)
        self._chunks = [c for c in self._chunks if c["doc_id"] != doc_id]
        self._save_manifest()
        self._rebuild_bm25()

        for candidate in self.uploads_dir.glob(f"{doc_id}_*"):
            candidate.unlink(missing_ok=True)
        (self.uploads_dir / doc_info.filename).unlink(missing_ok=True)
        return True

    def _dense_search(self, query: str, fetch_k: int, doc_ids: list[str] | None) -> list[dict[str, Any]]:
        if not self._chunks:
            return []

        vector_store = self._get_vector_store()
        chroma_filter = {"doc_id": {"$in": doc_ids}} if doc_ids else None
        try:
            docs = vector_store.similarity_search(query, k=fetch_k, filter=chroma_filter)
        except TypeError:
            docs = vector_store.similarity_search(query, k=fetch_k)

        allowed = set(doc_ids) if doc_ids else None
        results: list[dict[str, Any]] = []
        for doc in docs:
            meta = doc.metadata or {}
            doc_id = str(meta.get("doc_id", ""))
            if allowed is not None and doc_id not in allowed:
                continue
            chunk_id = str(meta.get("chunk_id") or f"{doc_id}::chunk_{meta.get('chunk_index', 0)}")
            results.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "filename": str(meta.get("filename", "documento")),
                    "page": int(meta.get("page", 1)),
                    "chunk_index": int(meta.get("chunk_index", 0)),
                    "content": doc.page_content,
                }
            )
            if len(results) >= fetch_k:
                break
        return results

    def _sparse_search(self, query: str, fetch_k: int, doc_ids: list[str] | None) -> list[dict[str, Any]]:
        if not self._chunks or self._bm25 is None:
            return []
        query_tokens = normalize_tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        allowed = set(doc_ids) if doc_ids else None

        scored: list[tuple[float, dict[str, Any]]] = []
        for idx, chunk in enumerate(self._chunks):
            if allowed is not None and chunk["doc_id"] not in allowed:
                continue
            score = float(scores[idx])
            if score > 0.0:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [chunk for _, chunk in scored[:fetch_k]]

    def search(self, query: str, top_k: int = 5, doc_ids: list[str] | None = None) -> list[dict[str, Any]]:
        """Run dense + BM25 search and fuse results with Reciprocal Rank Fusion (RRF)."""
        if not self._chunks:
            return []

        fetch_k = min(max(top_k * 3, 10), len(self._chunks))
        dense_hits = self._dense_search(query, fetch_k=fetch_k, doc_ids=doc_ids)
        sparse_hits = self._sparse_search(query, fetch_k=fetch_k, doc_ids=doc_ids)

        rrf_k = self.settings.rrf_k
        fused: dict[str, dict[str, Any]] = {}

        for rank, item in enumerate(dense_hits, start=1):
            cid = item["chunk_id"]
            entry = fused.setdefault(
                cid,
                {
                    **item,
                    "dense_rank": None,
                    "sparse_rank": None,
                    "rrf_score": 0.0,
                    "search_sources": [],
                },
            )
            entry["dense_rank"] = rank
            entry["rrf_score"] += 1.0 / (rrf_k + rank)
            if "dense" not in entry["search_sources"]:
                entry["search_sources"].append("dense")

        for rank, item in enumerate(sparse_hits, start=1):
            cid = item["chunk_id"]
            entry = fused.setdefault(
                cid,
                {
                    **item,
                    "dense_rank": None,
                    "sparse_rank": None,
                    "rrf_score": 0.0,
                    "search_sources": [],
                },
            )
            entry["sparse_rank"] = rank
            entry["rrf_score"] += 1.0 / (rrf_k + rank)
            if "bm25" not in entry["search_sources"]:
                entry["search_sources"].append("bm25")

        ranked = sorted(
            fused.values(),
            key=lambda item: (
                item["rrf_score"],
                1 if len(item["search_sources"]) > 1 else 0,
            ),
            reverse=True,
        )
        for item in ranked[:top_k]:
            item["rrf_score"] = round(float(item["rrf_score"]), 6)
        return ranked[:top_k]
