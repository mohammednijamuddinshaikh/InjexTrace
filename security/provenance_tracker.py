"""Layer 1: Document and passage-level provenance tracking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

from core.chunk_manager import DocumentChunk
from core.document_processor import ProcessedDocument
from core.vector_store import RetrievedChunk


@dataclass
class ProvenanceRecord:
    """Lineage metadata for a single document passage/chunk."""

    doc_id: str
    doc_name: str
    source_type: str
    page_number: int
    chunk_id: str
    upload_timestamp: str
    trust_classification: str
    sha256_hash: str = ""
    retrieval_count: int = 0
    last_retrieved_at: Optional[str] = None
    security_status: str = "unscanned"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ProvenanceTracker:
    """Maintains source lineage across ingestion, retrieval, and generation."""

    def __init__(self) -> None:
        self._documents: Dict[str, Dict[str, Any]] = {}
        self._records: Dict[str, ProvenanceRecord] = {}

    def register_document(
        self,
        document: ProcessedDocument,
        chunks: Sequence[DocumentChunk],
    ) -> List[ProvenanceRecord]:
        """Register a ProcessedDocument and all of its chunks."""
        self._documents[document.doc_id] = {
            "doc_id": document.doc_id,
            "doc_name": document.doc_name,
            "source_type": document.source_type,
            "upload_timestamp": document.upload_timestamp,
            "trust_classification": document.trust_classification,
            "total_pages": document.total_pages,
            "total_chunks": len(chunks),
            "sha256_hash": document.sha256_hash,
        }

        created: List[ProvenanceRecord] = []
        for chunk in chunks:
            record = ProvenanceRecord(
                doc_id=chunk.doc_id,
                doc_name=chunk.doc_name,
                source_type=chunk.source_type,
                page_number=chunk.page_number,
                chunk_id=chunk.chunk_id,
                upload_timestamp=chunk.upload_timestamp,
                trust_classification=chunk.trust_classification,
                sha256_hash=document.sha256_hash,
            )
            self._records[chunk.chunk_id] = record
            created.append(record)
        return created

    def register_chunk(self, chunk: DocumentChunk) -> ProvenanceRecord:
        """Register a standalone DocumentChunk (e.g., during benchmark runs)."""
        if chunk.chunk_id in self._records:
            return self._records[chunk.chunk_id]
        record = ProvenanceRecord(
            doc_id=chunk.doc_id,
            doc_name=chunk.doc_name,
            source_type=chunk.source_type,
            page_number=chunk.page_number,
            chunk_id=chunk.chunk_id,
            upload_timestamp=chunk.upload_timestamp,
            trust_classification=chunk.trust_classification,
        )
        self._records[chunk.chunk_id] = record
        return record

    def record_retrieval(
        self,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> List[ProvenanceRecord]:
        """Update retrieval lineage metadata while preserving original source info."""
        now = datetime.now(timezone.utc).isoformat()
        records: List[ProvenanceRecord] = []
        for rc in retrieved_chunks:
            record = self.register_chunk(rc.chunk)
            record.retrieval_count += 1
            record.last_retrieved_at = now
            records.append(record)
        return records

    def update_security_status(
        self,
        chunk_id: str,
        classification: str,
        quarantined: bool = False,
    ) -> Optional[ProvenanceRecord]:
        """Record security assessment status without mutating original source identity."""
        record = self._records.get(chunk_id)
        if record is None:
            return None
        record.security_status = classification
        if quarantined:
            record.trust_classification = "quarantined_untrusted"
        return record

    def get_record(self, chunk_id: str) -> Optional[ProvenanceRecord]:
        return self._records.get(chunk_id)

    def get_all_documents(self) -> List[Dict[str, Any]]:
        return list(self._documents.values())

    def get_all_records(self) -> List[ProvenanceRecord]:
        return list(self._records.values())

    def format_citations(
        self,
        permitted_chunks: Sequence[RetrievedChunk],
    ) -> List[Dict[str, Any]]:
        """Produce structured provenance citations for permitted chunks used in an answer."""
        citations: List[Dict[str, Any]] = []
        for rc in permitted_chunks:
            rec = self.register_chunk(rc.chunk)
            citations.append(
                {
                    "doc_id": rec.doc_id,
                    "doc_name": rec.doc_name,
                    "source_type": rec.source_type,
                    "page_number": rec.page_number,
                    "chunk_id": rec.chunk_id,
                    "upload_timestamp": rec.upload_timestamp,
                    "trust_classification": rec.trust_classification,
                    "similarity_score": round(rc.score, 4),
                    "security_status": rec.security_status,
                }
            )
        return citations
