"""Page-aware text chunking with provenance metadata preservation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from config import CONFIG
from core.document_processor import ProcessedDocument


@dataclass(frozen=True)
class DocumentChunk:
    """Single text chunk retaining full source provenance metadata."""

    chunk_id: str
    doc_id: str
    doc_name: str
    source_type: str
    page_number: int
    chunk_index: int
    upload_timestamp: str
    trust_classification: str
    text: str
    char_count: int
    start_char: int
    end_char: int

    def to_dict(self) -> Dict[str, Any]:
        """Serialize chunk and provenance metadata to a dictionary."""
        return asdict(self)


class ChunkManager:
    """Splits processed documents into overlapping, boundary-aware chunks."""

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> None:
        self.chunk_size = chunk_size if chunk_size is not None else CONFIG.chunk_size
        self.chunk_overlap = (
            chunk_overlap if chunk_overlap is not None else CONFIG.chunk_overlap
        )

        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0.")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                "chunk_overlap must be >= 0 and strictly less than chunk_size."
            )

    def _find_split_point(self, text: str, start: int, max_end: int) -> int:
        """Choose a clean boundary (paragraph, newline, sentence, or space) near max_end."""
        if max_end >= len(text):
            return len(text)

        window = text[start:max_end]
        min_acceptable = max(1, int(len(window) * 0.5))

        for delimiter in ("\n\n", "\n", ". ", "! ", "? ", "; ", " "):
            idx = window.rfind(delimiter)
            if idx >= min_acceptable:
                return start + idx + len(delimiter)

        return max_end

    def split_text_with_offsets(self, text: str) -> List[tuple[str, int, int]]:
        """Split raw text into (chunk_text, start_char, end_char) tuples."""
        cleaned = text.strip()
        if not cleaned:
            return []

        results: List[tuple[str, int, int]] = []
        text_len = len(cleaned)
        start = 0

        while start < text_len:
            max_end = min(start + self.chunk_size, text_len)
            end = self._find_split_point(cleaned, start, max_end)

            # Guarantee forward progress even on degenerate inputs
            if end <= start:
                end = max_end

            chunk_text = cleaned[start:end].strip()
            if chunk_text:
                results.append((chunk_text, start, end))

            if end >= text_len:
                break

            next_start = max(start + 1, end - self.chunk_overlap)
            start = next_start

        return results

    def chunk_document(self, document: ProcessedDocument) -> List[DocumentChunk]:
        """Split every non-empty page of a ProcessedDocument into DocumentChunks."""
        chunks: List[DocumentChunk] = []
        global_index = 0

        for page in document.pages:
            if not page.text.strip():
                continue

            page_slices = self.split_text_with_offsets(page.text)
            for page_chunk_idx, (chunk_text, start_char, end_char) in enumerate(
                page_slices
            ):
                chunk_id = (
                    f"{document.doc_id}_p{page.page_number}_c{page_chunk_idx}"
                )
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        doc_id=document.doc_id,
                        doc_name=document.doc_name,
                        source_type=document.source_type,
                        page_number=page.page_number,
                        chunk_index=global_index,
                        upload_timestamp=document.upload_timestamp,
                        trust_classification=document.trust_classification,
                        text=chunk_text,
                        char_count=len(chunk_text),
                        start_char=start_char,
                        end_char=end_char,
                    )
                )
                global_index += 1

        return chunks
