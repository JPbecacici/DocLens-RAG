from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}


class UnsupportedFileTypeError(ValueError):
    """Raised when an uploaded file extension is not supported."""


class EmptyDocumentError(ValueError):
    """Raised when no readable text could be extracted from a file."""


def _decode_text(raw: bytes) -> str:
    """Decode bytes using UTF-8 with Latin-1 fallback."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace")


def parse_file_to_documents(file_path: Path, doc_id: str, filename: str) -> tuple[list[Document], int]:
    """Parse PDF, Markdown, or plain-text file into page-level LangChain Documents."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Formato '{ext or 'desconhecido'}' não suportado. Envie arquivos PDF, Markdown (.md) ou TXT."
        )

    file_type = ext.lstrip(".")
    docs: list[Document] = []

    if ext == ".pdf":
        reader = PdfReader(str(file_path))
        total_pages = len(reader.pages)
        for page_idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "doc_id": doc_id,
                        "filename": filename,
                        "page": page_idx,
                        "file_type": file_type,
                    },
                )
            )
    else:
        text = _decode_text(file_path.read_bytes()).strip()
        total_pages = 1
        if text:
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "doc_id": doc_id,
                        "filename": filename,
                        "page": 1,
                        "file_type": file_type,
                    },
                )
            )

    if not docs:
        raise EmptyDocumentError(f"Não foi possível extrair texto legível de '{filename}'.")

    return docs, total_pages


def split_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split page-level documents into overlapping chunks with deterministic chunk metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    for idx, chunk in enumerate(chunks):
        doc_id = str(chunk.metadata.get("doc_id", "unknown"))
        chunk.metadata["chunk_index"] = idx
        chunk.metadata["chunk_id"] = f"{doc_id}::chunk_{idx}"

    return chunks
