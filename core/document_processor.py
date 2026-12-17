"""Safe document validation and text extraction for InjexTrace.

Supports PDF (via PyMuPDF with pdfplumber fallback) and plain-text uploads.
All uploaded documents are treated as untrusted external content by default
and validated for extension, file size, filename safety, and magic bytes.
"""

from __future__ import annotations

import hashlib
import io
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import pdfplumber
import pymupdf

from config import CONFIG


class DocumentValidationError(ValueError):
    """Raised when an uploaded file fails security or format validation."""


class DocumentProcessingError(RuntimeError):
    """Raised when text extraction fails on a validated document."""


@dataclass(frozen=True)
class PageContent:
    """Extracted text content for a single document page."""

    page_number: int
    text: str
    char_count: int
    extraction_method: str


@dataclass(frozen=True)
class ProcessedDocument:
    """Validated and extracted document with base provenance attributes."""

    doc_id: str
    doc_name: str
    source_type: str
    upload_timestamp: str
    file_size_bytes: int
    sha256_hash: str
    trust_classification: str
    total_pages: int
    pages: List[PageContent] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        """Concatenate non-empty page texts in page order."""
        return "\n\n".join(page.text for page in self.pages if page.text.strip())

    @property
    def total_chars(self) -> int:
        return sum(page.char_count for page in self.pages)


class DocumentProcessor:
    """Validates uploaded files and extracts page-level text safely."""

    PDF_MAGIC_HEADER = b"%PDF-"
    DEFAULT_TRUST_CLASSIFICATION = "untrusted_external"

    def __init__(
        self,
        allowed_extensions: Optional[Tuple[str, ...]] = None,
        max_file_size_bytes: Optional[int] = None,
    ) -> None:
        self.allowed_extensions = tuple(
            ext.lower()
            for ext in (allowed_extensions or CONFIG.allowed_extensions)
        )
        self.max_file_size_bytes = (
            max_file_size_bytes
            if max_file_size_bytes is not None
            else CONFIG.max_file_size_bytes
        )

    @staticmethod
    def sanitize_filename(filename: str) -> str:
        """Strip directory paths and unsafe characters from a filename."""
        # Extract base name across both POSIX and Windows separators
        base_name = Path(filename.replace("\\", "/")).name.strip()
        # Replace anything outside alphanumerics, dot, underscore, hyphen, space
        cleaned = re.sub(r"[^A-Za-z0-9._\- ]+", "_", base_name)
        cleaned = cleaned.strip(". ")
        if not cleaned:
            raise DocumentValidationError("Filename is empty or invalid.")
        return cleaned

    def validate_upload(self, filename: str, raw_bytes: bytes) -> Tuple[str, str]:
        """Validate filename, extension, size, and file signature.

        Returns:
            Tuple of (sanitized_filename, source_type).
        """
        safe_name = self.sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()

        if ext not in self.allowed_extensions:
            allowed_str = ", ".join(self.allowed_extensions)
            raise DocumentValidationError(
                f"Unsupported file type '{ext}'. Allowed types: {allowed_str}."
            )

        if not raw_bytes:
            raise DocumentValidationError("Uploaded file is empty (0 bytes).")

        if len(raw_bytes) > self.max_file_size_bytes:
            max_mb = self.max_file_size_bytes / (1024 * 1024)
            raise DocumentValidationError(
                f"File exceeds maximum allowed size of {max_mb:.1f} MB."
            )

        if ext == ".pdf":
            # Allow leading whitespace/BOM before %PDF- as some generators add one
            header_window = raw_bytes[:1024].lstrip()
            if not header_window.startswith(self.PDF_MAGIC_HEADER):
                raise DocumentValidationError(
                    "Invalid PDF signature: file header does not start with %PDF-."
                )
            return safe_name, "pdf"

        if ext == ".txt":
            if b"\x00" in raw_bytes:
                raise DocumentValidationError(
                    "Invalid text file: binary null bytes detected."
                )
            try:
                raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise DocumentValidationError(
                    "Text file must be valid UTF-8 encoded text."
                ) from exc
            return safe_name, "txt"

        raise DocumentValidationError(f"Unsupported extension '{ext}'.")

    @staticmethod
    def _clean_page_text(text: str) -> str:
        """Normalize line endings and excess blank lines while preserving structure."""
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        # Collapse 3+ consecutive newlines into 2, trim trailing spaces per line
        lines = [line.rstrip() for line in normalized.split("\n")]
        joined = "\n".join(lines)
        joined = re.sub(r"\n{3,}", "\n\n", joined)
        return joined.strip()

    def _extract_pdf_pages(self, raw_bytes: bytes) -> List[PageContent]:
        """Extract text page-by-page with PyMuPDF and fallback to pdfplumber."""
        pages: List[PageContent] = []
        plumber_doc = None

        try:
            pdf_doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
        except Exception as exc:
            raise DocumentProcessingError(
                f"Failed to open PDF document: {exc}"
            ) from exc

        try:
            if getattr(pdf_doc, "needs_pass", False):
                raise DocumentValidationError(
                    "Password-protected or encrypted PDFs are not supported."
                )

            if pdf_doc.page_count == 0:
                raise DocumentValidationError("PDF contains zero pages.")

            for idx in range(pdf_doc.page_count):
                page_num = idx + 1
                method = "pymupdf"
                text = ""

                try:
                    page = pdf_doc.load_page(idx)
                    text = page.get_text("text") or ""
                except Exception:
                    text = ""

                # Fallback to pdfplumber when PyMuPDF finds no extractable text
                if not text.strip():
                    try:
                        if plumber_doc is None:
                            plumber_doc = pdfplumber.open(io.BytesIO(raw_bytes))
                        if idx < len(plumber_doc.pages):
                            fallback_text = plumber_doc.pages[idx].extract_text() or ""
                            if fallback_text.strip():
                                text = fallback_text
                                method = "pdfplumber"
                    except Exception:
                        pass

                cleaned = self._clean_page_text(text)
                pages.append(
                    PageContent(
                        page_number=page_num,
                        text=cleaned,
                        char_count=len(cleaned),
                        extraction_method=method,
                    )
                )
        finally:
            pdf_doc.close()
            if plumber_doc is not None:
                plumber_doc.close()

        if not any(page.text.strip() for page in pages):
            raise DocumentProcessingError(
                "No extractable text found in PDF (it may be scanned images only)."
            )

        return pages

    def _extract_txt_pages(self, raw_bytes: bytes) -> List[PageContent]:
        """Extract plain-text upload as a single logical page."""
        decoded = raw_bytes.decode("utf-8")
        cleaned = self._clean_page_text(decoded)
        if not cleaned:
            raise DocumentProcessingError("Text document contains only whitespace.")
        return [
            PageContent(
                page_number=1,
                text=cleaned,
                char_count=len(cleaned),
                extraction_method="utf8_text",
            )
        ]

    def process_uploaded_bytes(
        self,
        filename: str,
        raw_bytes: bytes,
        trust_classification: str = DEFAULT_TRUST_CLASSIFICATION,
        save_to_dir: Optional[Path] = None,
    ) -> ProcessedDocument:
        """Validate and extract a document from raw uploaded bytes."""
        safe_name, source_type = self.validate_upload(filename, raw_bytes)

        if source_type == "pdf":
            pages = self._extract_pdf_pages(raw_bytes)
        else:
            pages = self._extract_txt_pages(raw_bytes)

        doc_id = f"doc_{uuid.uuid4().hex[:12]}"
        sha256_hash = hashlib.sha256(raw_bytes).hexdigest()
        upload_timestamp = datetime.now(timezone.utc).isoformat()

        if save_to_dir is not None:
            save_to_dir.mkdir(parents=True, exist_ok=True)
            target_path = save_to_dir / f"{doc_id}_{safe_name}"
            target_path.write_bytes(raw_bytes)

        return ProcessedDocument(
            doc_id=doc_id,
            doc_name=safe_name,
            source_type=source_type,
            upload_timestamp=upload_timestamp,
            file_size_bytes=len(raw_bytes),
            sha256_hash=sha256_hash,
            trust_classification=trust_classification,
            total_pages=len(pages),
            pages=pages,
        )

    def process_file(
        self,
        file_path: Path | str,
        trust_classification: str = DEFAULT_TRUST_CLASSIFICATION,
    ) -> ProcessedDocument:
        """Validate and extract a document from a local file path."""
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise DocumentValidationError(f"File not found: {path}")

        file_size = path.stat().st_size
        if file_size > self.max_file_size_bytes:
            max_mb = self.max_file_size_bytes / (1024 * 1024)
            raise DocumentValidationError(
                f"File exceeds maximum allowed size of {max_mb:.1f} MB."
            )

        raw_bytes = path.read_bytes()
        return self.process_uploaded_bytes(
            filename=path.name,
            raw_bytes=raw_bytes,
            trust_classification=trust_classification,
        )
