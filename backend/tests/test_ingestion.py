from pathlib import Path
from pypdf import PdfWriter
import pytest

from app.services.ingestion import (
    EmptyDocumentError,
    UnsupportedFileTypeError,
    parse_file_to_documents,
    split_documents,
)


def test_parse_and_split_markdown(tmp_path: Path) -> None:
    md_path = tmp_path / "politica.md"
    md_path.write_text(
        "# Política Interna\n\n## Benefícios\n" + ("Auxílio home office de R$ 350,00. " * 25),
        encoding="utf-8",
    )

    docs, page_count = parse_file_to_documents(md_path, doc_id="doc1", filename="politica.md")
    assert page_count == 1
    assert len(docs) == 1
    assert docs[0].metadata["doc_id"] == "doc1"
    assert docs[0].metadata["filename"] == "politica.md"

    chunks = split_documents(docs, chunk_size=220, chunk_overlap=30)
    assert len(chunks) >= 2
    for idx, chunk in enumerate(chunks):
        assert chunk.metadata["chunk_index"] == idx
        assert chunk.metadata["chunk_id"] == f"doc1::chunk_{idx}"
        assert chunk.metadata["page"] == 1


def test_parse_unsupported_extension_raises(tmp_path: Path) -> None:
    bad_path = tmp_path / "planilha.xlsx"
    bad_path.write_bytes(b"binary")

    with pytest.raises(UnsupportedFileTypeError):
        parse_file_to_documents(bad_path, doc_id="doc2", filename="planilha.xlsx")


def test_parse_empty_text_raises(tmp_path: Path) -> None:
    empty_path = tmp_path / "vazio.txt"
    empty_path.write_text("   \n  ", encoding="utf-8")

    with pytest.raises(EmptyDocumentError):
        parse_file_to_documents(empty_path, doc_id="doc3", filename="vazio.txt")


def test_parse_pdf_handles_blank_pages(tmp_path: Path) -> None:
    pdf_path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with pdf_path.open("wb") as handle:
        writer.write(handle)

    with pytest.raises(EmptyDocumentError):
        parse_file_to_documents(pdf_path, doc_id="doc4", filename="blank.pdf")
