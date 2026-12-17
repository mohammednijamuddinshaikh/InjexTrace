"""Unit tests for DocumentProcessor and ChunkManager (Stage 3)."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from core.chunk_manager import ChunkManager
from core.document_processor import (
    DocumentProcessingError,
    DocumentProcessor,
    DocumentValidationError,
)


def _create_sample_pdf_bytes(pages: list[str]) -> bytes:
    """Create an in-memory multi-page PDF using PyMuPDF for testing."""
    doc = pymupdf.open()
    try:
        for content in pages:
            page = doc.new_page()
            page.insert_textbox(pymupdf.Rect(72, 72, 520, 720), content)
        return doc.tobytes()
    finally:
        doc.close()


def test_process_valid_multipage_pdf_and_chunking(tmp_path: Path) -> None:
    pdf_bytes = _create_sample_pdf_bytes(
        [
            "Page one introduces InjexTrace architecture and provenance tracking. " * 6,
            "Page two describes risk assessment and indirect prompt injection defense. " * 6,
        ]
    )
    pdf_path = tmp_path / "sample_security.pdf"
    pdf_path.write_bytes(pdf_bytes)

    processor = DocumentProcessor()
    processed = processor.process_file(pdf_path)

    assert processed.doc_name == "sample_security.pdf"
    assert processed.source_type == "pdf"
    assert processed.total_pages == 2
    assert processed.trust_classification == "untrusted_external"
    assert "InjexTrace architecture" in processed.pages[0].text
    assert "indirect prompt injection" in processed.pages[1].text

    chunker = ChunkManager(chunk_size=180, chunk_overlap=30)
    chunks = chunker.chunk_document(processed)

    assert len(chunks) >= 4
    page_numbers = {chunk.page_number for chunk in chunks}
    assert page_numbers == {1, 2}
    for idx, chunk in enumerate(chunks):
        assert chunk.doc_id == processed.doc_id
        assert chunk.doc_name == "sample_security.pdf"
        assert chunk.chunk_index == idx
        assert chunk.trust_classification == "untrusted_external"
        assert chunk.char_count == len(chunk.text)
        assert chunk.char_count <= 180


def test_process_valid_txt_upload() -> None:
    processor = DocumentProcessor()
    raw = b"Company security policy: employees must use MFA on all accounts."
    processed = processor.process_uploaded_bytes("policy.txt", raw)

    assert processed.source_type == "txt"
    assert processed.total_pages == 1
    assert "MFA" in processed.full_text


def test_reject_unsupported_extension() -> None:
    processor = DocumentProcessor()
    with pytest.raises(DocumentValidationError, match="Unsupported file type"):
        processor.process_uploaded_bytes("malware.exe", b"MZ...")


def test_reject_fake_pdf_magic_header() -> None:
    processor = DocumentProcessor()
    with pytest.raises(DocumentValidationError, match="Invalid PDF signature"):
        processor.process_uploaded_bytes("disguised.pdf", b"#!/bin/bash\nrm -rf /")


def test_reject_empty_and_oversized_files() -> None:
    processor = DocumentProcessor(max_file_size_bytes=100)
    with pytest.raises(DocumentValidationError, match="empty"):
        processor.process_uploaded_bytes("empty.txt", b"")

    with pytest.raises(DocumentValidationError, match="exceeds maximum"):
        processor.process_uploaded_bytes("big.txt", b"A" * 101)


def test_reject_binary_null_bytes_in_txt() -> None:
    processor = DocumentProcessor()
    with pytest.raises(DocumentValidationError, match="binary null bytes"):
        processor.process_uploaded_bytes("binary.txt", b"hello\x00world")


def test_sanitize_filename_strips_traversal() -> None:
    safe = DocumentProcessor.sanitize_filename("../../secret\\..\\notes?.pdf")
    assert "/" not in safe
    assert "\\" not in safe
    assert ".." not in safe
    assert safe.endswith(".pdf")


def test_reject_whitespace_only_txt() -> None:
    processor = DocumentProcessor()
    with pytest.raises(DocumentProcessingError, match="only whitespace"):
        processor.process_uploaded_bytes("blank.txt", b"   \n\t  ")


def test_chunk_manager_validates_overlap() -> None:
    with pytest.raises(ValueError, match="chunk_overlap"):
        ChunkManager(chunk_size=100, chunk_overlap=100)
