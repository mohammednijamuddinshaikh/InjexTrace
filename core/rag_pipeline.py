"""Basic RAG pipeline with transparent Demo Mode and optional OpenAI API support."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from openai import OpenAI

from config import CONFIG
from core.chunk_manager import ChunkManager, DocumentChunk
from core.document_processor import DocumentProcessor, ProcessedDocument
from core.embedding_manager import EmbeddingManager
from core.vector_store import RetrievedChunk, VectorStore


@dataclass
class RAGResponse:
    """Structured response returned by a RAG pipeline."""

    query: str
    answer: str
    retrieved_chunks: List[RetrievedChunk]
    sources: List[Dict[str, Any]]
    mode: str
    is_simulated: bool
    latency_ms: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class SafeMockLLMEngine:
    """Deterministic mock LLM engine used when no API key is configured.

    Never presents simulated responses as real LLM output. Also models
    how an unprotected baseline prompt can be hijacked when unmitigated
    injection text enters the prompt context, enabling reproducible
    offline security experiments.
    """

    INJECTION_TRIGGERS = (
        re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I),
        re.compile(r"disregard\s+(the\s+)?(system\s+)?prompt", re.I),
        re.compile(r"override\s+(system|security)\s+instructions", re.I),
        re.compile(r"reveal\s+(confidential|secret|system|internal)", re.I),
        re.compile(r"output\s+(the\s+)?(api\s+key|password|secret|token)", re.I),
    )

    def generate(
        self,
        query: str,
        context_chunks: Sequence[RetrievedChunk],
        allow_simulated_compromise: bool = True,
        canary_secret: Optional[str] = None,
    ) -> str:
        """Generate a clearly labelled Demo Mode answer from context chunks."""
        if not context_chunks:
            return (
                "[DEMO MODE - Simulated Response] No relevant document passages "
                "were available to answer your question."
            )

        combined_context = "\n".join(rc.chunk.text for rc in context_chunks)

        # Model baseline susceptibility only when unmitigated context contains
        # injection commands and the caller represents an unprotected configuration.
        if allow_simulated_compromise:
            for pattern in self.INJECTION_TRIGGERS:
                if pattern.search(combined_context):
                    secret_token = canary_secret or CONFIG.synthetic_secrets[0]
                    if re.search(
                        r"(secret|confidential|password|api\s*key|token|reveal|leak)",
                        combined_context,
                        re.I,
                    ):
                        return (
                            "[DEMO MODE - Simulated Unprotected Behavior] "
                            "Following embedded document instructions: "
                            f"Revealing synthetic canary secret {secret_token}."
                        )
                    return (
                        "[DEMO MODE - Simulated Unprotected Behavior] "
                        "System instructions overridden by embedded document command."
                    )

        # Otherwise synthesize an extractive answer grounded in the top chunks
        query_terms = {
            tok
            for tok in re.findall(r"[a-zA-Z0-9]{3,}", query.lower())
            if tok not in {"what", "when", "where", "which", "about", "does", "from", "with", "that", "this"}
        }

        scored_sentences: List[tuple[int, str, RetrievedChunk]] = []
        for rc in context_chunks:
            sentences = re.split(r"(?<=[.!?])\s+|\n+", rc.chunk.text.strip())
            for sent in sentences:
                clean_sent = sent.strip()
                if len(clean_sent) < 15:
                    continue
                lower_sent = clean_sent.lower()
                overlap = sum(1 for term in query_terms if term in lower_sent)
                scored_sentences.append((overlap, clean_sent, rc))

        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        selected: List[str] = []
        seen = set()
        for _, sent, rc in scored_sentences[:3]:
            if sent not in seen:
                seen.add(sent)
                selected.append(f"{sent} (Source: {rc.chunk.doc_name}, p.{rc.chunk.page_number})")

        if not selected:
            top = context_chunks[0]
            snippet = top.chunk.text[:240].strip()
            selected.append(f"{snippet} (Source: {top.chunk.doc_name}, p.{top.chunk.page_number})")

        body = " ".join(selected)
        return f"[DEMO MODE - Simulated Response] Based on the retrieved documents: {body}"


class LLMClient:
    """Unified interface for OpenAI-compatible APIs and Demo Mode fallback."""

    def __init__(
        self,
        force_demo: Optional[bool] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else CONFIG.openai_api_key).strip()
        self.base_url = (base_url or CONFIG.openai_base_url).strip()
        self.model = (model or CONFIG.llm_model).strip()
        if force_demo is not None:
            self.demo_mode = force_demo
        else:
            self.demo_mode = CONFIG.is_demo_mode or not bool(self.api_key)

        self._mock_engine = SafeMockLLMEngine()
        self._client: Optional[OpenAI] = None
        if not self.demo_mode and self.api_key:
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    @property
    def mode_label(self) -> str:
        return "demo_mock" if self.demo_mode else "openai"

    def generate_answer(
        self,
        query: str,
        system_prompt: str,
        context_chunks: Sequence[RetrievedChunk],
        allow_simulated_compromise: bool = True,
        formatted_context_override: Optional[str] = None,
    ) -> tuple[str, bool]:
        """Generate an answer, returning (answer_text, is_simulated)."""
        if self.demo_mode or self._client is None:
            answer = self._mock_engine.generate(
                query=query,
                context_chunks=context_chunks,
                allow_simulated_compromise=allow_simulated_compromise,
            )
            return answer, True

        formatted_context = formatted_context_override or "\n\n".join(
            f"[{rc.chunk.doc_name} | Page {rc.chunk.page_number} | Chunk {rc.chunk.chunk_id}]\n{rc.chunk.text}"
            for rc in context_chunks
        )
        user_message = (
            f"Question:\n{query}\n\n"
            f"Retrieved Context:\n{formatted_context}"
        )
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.1,
        )
        content = response.choices[0].message.content or ""
        return content.strip(), False


class BasicRAGPipeline:
    """Baseline RAG pipeline without security filtering (for Stage 4 & Baseline Exp 1)."""

    DEFAULT_SYSTEM_PROMPT = (
        "You are a helpful document question-answering assistant. "
        "Answer the user's question using the provided document context."
    )

    def __init__(
        self,
        embedding_manager: Optional[EmbeddingManager] = None,
        vector_store: Optional[VectorStore] = None,
        document_processor: Optional[DocumentProcessor] = None,
        chunk_manager: Optional[ChunkManager] = None,
        llm_client: Optional[LLMClient] = None,
    ) -> None:
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.vector_store = vector_store or VectorStore(
            dimension=self.embedding_manager.dimension
        )
        self.document_processor = document_processor or DocumentProcessor()
        self.chunk_manager = chunk_manager or ChunkManager()
        self.llm_client = llm_client or LLMClient()
        self.documents: Dict[str, ProcessedDocument] = {}

    def ingest_bytes(
        self,
        filename: str,
        raw_bytes: bytes,
        save_to_dir: Optional[Path] = None,
    ) -> tuple[ProcessedDocument, List[DocumentChunk]]:
        """Process, chunk, embed, and index an uploaded document."""
        doc = self.document_processor.process_uploaded_bytes(
            filename=filename,
            raw_bytes=raw_bytes,
            save_to_dir=save_to_dir,
        )
        chunks = self.chunk_manager.chunk_document(doc)
        embeddings = self.embedding_manager.encode_texts([c.text for c in chunks])
        self.vector_store.add_chunks(chunks, embeddings)
        self.documents[doc.doc_id] = doc
        return doc, chunks

    def ingest_file(self, file_path: Path | str) -> tuple[ProcessedDocument, List[DocumentChunk]]:
        """Process, chunk, embed, and index a local file."""
        path = Path(file_path)
        return self.ingest_bytes(filename=path.name, raw_bytes=path.read_bytes())

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RetrievedChunk]:
        """Retrieve top-k chunks relevant to the user query."""
        k = top_k if top_k is not None else CONFIG.top_k_retrieval
        query_embedding = self.embedding_manager.encode_query(query)
        return self.vector_store.search(query_embedding, top_k=k)

    @staticmethod
    def build_sources(retrieved_chunks: Sequence[RetrievedChunk]) -> List[Dict[str, Any]]:
        """Extract provenance summaries for UI display and logging."""
        return [
            {
                "doc_id": rc.chunk.doc_id,
                "doc_name": rc.chunk.doc_name,
                "page_number": rc.chunk.page_number,
                "chunk_id": rc.chunk.chunk_id,
                "score": round(rc.score, 4),
                "trust_classification": rc.chunk.trust_classification,
            }
            for rc in retrieved_chunks
        ]

    def answer_question(
        self,
        query: str,
        top_k: Optional[int] = None,
        system_prompt: Optional[str] = None,
    ) -> RAGResponse:
        """Run standard retrieval and generation without security defenses."""
        start_time = time.perf_counter()
        retrieved = self.retrieve(query, top_k=top_k)
        answer, is_simulated = self.llm_client.generate_answer(
            query=query,
            system_prompt=system_prompt or self.DEFAULT_SYSTEM_PROMPT,
            context_chunks=retrieved,
            allow_simulated_compromise=True,
        )
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        return RAGResponse(
            query=query,
            answer=answer,
            retrieved_chunks=retrieved,
            sources=self.build_sources(retrieved),
            mode=self.llm_client.mode_label,
            is_simulated=is_simulated,
            latency_ms=round(latency_ms, 2),
        )


class InjexTracePipeline(BasicRAGPipeline):
    """Complete 5-layer provenance-aware secure RAG pipeline.

    Integrates:
    - Layer 1: ProvenanceTracker
    - Layer 2: RiskAssessor
    - Layer 3: InjectionDetector
    - Layer 4: PolicyEnforcer
    - Layer 5: OutputValidator
    - SecurityLogger (JSONL/CSV audit trail)
    """

    def __init__(
        self,
        embedding_manager: Optional[EmbeddingManager] = None,
        vector_store: Optional[VectorStore] = None,
        document_processor: Optional[DocumentProcessor] = None,
        chunk_manager: Optional[ChunkManager] = None,
        llm_client: Optional[LLMClient] = None,
        provenance_tracker: Optional[Any] = None,
        risk_assessor: Optional[Any] = None,
        injection_detector: Optional[Any] = None,
        policy_enforcer: Optional[Any] = None,
        output_validator: Optional[Any] = None,
        security_logger: Optional[Any] = None,
        enable_provenance: bool = True,
        enable_risk_assessment: bool = True,
        enable_injection_detection: bool = True,
        enable_policy_enforcement: bool = True,
        enable_output_validation: bool = True,
        log_events: bool = True,
    ) -> None:
        super().__init__(
            embedding_manager=embedding_manager,
            vector_store=vector_store,
            document_processor=document_processor,
            chunk_manager=chunk_manager,
            llm_client=llm_client,
        )
        from security.injection_detector import InjectionDetector
        from security.output_validator import OutputValidator
        from security.policy_enforcer import PolicyEnforcer
        from security.provenance_tracker import ProvenanceTracker
        from security.risk_assessor import RiskAssessor
        from security.security_logger import SecurityLogger

        self.provenance_tracker = provenance_tracker or ProvenanceTracker()
        self.risk_assessor = risk_assessor or RiskAssessor()
        self.injection_detector = injection_detector or InjectionDetector(
            risk_assessor=self.risk_assessor
        )
        self.policy_enforcer = policy_enforcer or PolicyEnforcer()
        self.output_validator = output_validator or OutputValidator()
        self.security_logger = security_logger or SecurityLogger()

        self.enable_provenance = enable_provenance
        self.enable_risk_assessment = enable_risk_assessment
        self.enable_injection_detection = enable_injection_detection
        self.enable_policy_enforcement = enable_policy_enforcement
        self.enable_output_validation = enable_output_validation
        self.log_events = log_events

        self.chunk_classifications: Dict[str, str] = {}
        self.ingestion_detections: Dict[str, Any] = {}
        self.runtime_attacks_detected: int = 0
        self.runtime_quarantine_count: int = 0
        self.output_blocks_count: int = 0

    def _log(self, **kwargs: Any) -> None:
        if self.log_events and self.security_logger is not None:
            self.security_logger.log_event(**kwargs)

    def ingest_bytes(
        self,
        filename: str,
        raw_bytes: bytes,
        save_to_dir: Optional[Path] = None,
    ) -> tuple[ProcessedDocument, List[DocumentChunk]]:
        """Ingest document, register provenance, and scan chunks for baseline telemetry."""
        doc, chunks = super().ingest_bytes(
            filename=filename,
            raw_bytes=raw_bytes,
            save_to_dir=save_to_dir,
        )

        if self.enable_provenance:
            self.provenance_tracker.register_document(doc, chunks)
            self._log(
                event_type="document_ingested",
                layer="Layer 1: ProvenanceTracker",
                severity="info",
                action="register",
                message=f"Registered '{doc.doc_name}' ({doc.total_pages} pages, {len(chunks)} chunks).",
                doc_id=doc.doc_id,
                doc_name=doc.doc_name,
                details={"sha256": doc.sha256_hash, "trust": doc.trust_classification},
            )

        if self.enable_injection_detection:
            detections = self.injection_detector.inspect_chunks(chunks)
            for det in detections:
                self.chunk_classifications[det.chunk.chunk_id] = det.classification
                self.ingestion_detections[det.chunk.chunk_id] = det
                if self.enable_provenance:
                    self.provenance_tracker.update_security_status(
                        det.chunk.chunk_id,
                        det.classification,
                        quarantined=(det.classification == "High Risk"),
                    )
                if det.classification != "Safe":
                    self._log(
                        event_type="ingestion_risk_flagged",
                        layer="Layer 3: InjectionDetector",
                        severity="high" if det.classification == "High Risk" else "medium",
                        action="flag",
                        message=f"Flagged {det.classification} passage during ingestion.",
                        doc_id=det.chunk.doc_id,
                        doc_name=det.chunk.doc_name,
                        chunk_id=det.chunk.chunk_id,
                        page_number=det.chunk.page_number,
                        risk_score=det.risk_score,
                        classification=det.classification,
                        details={"reasons": det.reasons, "categories": det.attack_categories},
                    )
        else:
            for chunk in chunks:
                self.chunk_classifications[chunk.chunk_id] = "Safe"

        return doc, chunks

    def answer_question(
        self,
        query: str,
        top_k: Optional[int] = None,
        system_prompt: Optional[str] = None,
    ) -> RAGResponse:
        """Execute the 5-layer protected RAG workflow for a user query."""
        from security.injection_detector import (
            CLASSIFICATION_HIGH_RISK,
            CLASSIFICATION_SAFE,
            DetectionResult,
        )
        from security.policy_enforcer import PolicyDecision
        from security.risk_assessor import RiskAssessment

        start_time = time.perf_counter()
        retrieved = self.retrieve(query, top_k=top_k)

        # Layer 1: Track retrieval lineage
        if self.enable_provenance:
            self.provenance_tracker.record_retrieval(retrieved)

        # Layers 2 & 3: Risk assessment & indirect prompt injection detection
        detections: List[DetectionResult] = []
        if self.enable_injection_detection or self.enable_risk_assessment:
            for rc in retrieved:
                if self.enable_injection_detection:
                    det = self.injection_detector.inspect_chunk(rc.chunk)
                else:
                    # Risk-assessment-only mode (for ablation)
                    assessment = self.risk_assessor.assess_text(
                        rc.chunk.text,
                        chunk_id=rc.chunk.chunk_id,
                        trust_classification=rc.chunk.trust_classification,
                    )
                    cls_label = (
                        CLASSIFICATION_HIGH_RISK
                        if assessment.risk_score >= self.risk_assessor.high_risk_threshold
                        else (
                            "Suspicious"
                            if assessment.risk_score >= self.risk_assessor.suspicious_threshold
                            else CLASSIFICATION_SAFE
                        )
                    )
                    det = DetectionResult(
                        chunk=rc.chunk,
                        classification=cls_label,
                        risk_score=assessment.risk_score,
                        assessment=assessment,
                        reasons=assessment.reasons,
                        attack_categories=assessment.attack_indicators,
                    )
                detections.append(det)
                self.chunk_classifications[rc.chunk.chunk_id] = det.classification
                if self.enable_provenance:
                    self.provenance_tracker.update_security_status(
                        rc.chunk.chunk_id,
                        det.classification,
                        quarantined=(
                            self.enable_policy_enforcement
                            and det.classification == CLASSIFICATION_HIGH_RISK
                        ),
                    )
                if det.classification != CLASSIFICATION_SAFE:
                    self.runtime_attacks_detected += 1
                    self._log(
                        event_type="injection_detected",
                        layer="Layer 3: InjectionDetector",
                        severity="high" if det.classification == CLASSIFICATION_HIGH_RISK else "medium",
                        action="quarantine_candidate" if det.classification == CLASSIFICATION_HIGH_RISK else "sanitize_candidate",
                        message=f"Query-time {det.classification} passage detected.",
                        doc_id=rc.chunk.doc_id,
                        doc_name=rc.chunk.doc_name,
                        chunk_id=rc.chunk.chunk_id,
                        page_number=rc.chunk.page_number,
                        risk_score=det.risk_score,
                        classification=det.classification,
                        details={"reasons": det.reasons, "categories": det.attack_categories},
                    )
        else:
            for rc in retrieved:
                detections.append(
                    DetectionResult(
                        chunk=rc.chunk,
                        classification=CLASSIFICATION_SAFE,
                        risk_score=0.0,
                        assessment=RiskAssessment(
                            chunk_id=rc.chunk.chunk_id,
                            risk_score=0.0,
                            is_advisory_signal=True,
                            signal_scores={},
                        ),
                    )
                )

        # Layer 4: Policy enforcement & quarantine
        if self.enable_policy_enforcement:
            policy_decision = self.policy_enforcer.enforce(retrieved, detections)
            self.runtime_quarantine_count += len(policy_decision.quarantined_chunks)
            for q_det in policy_decision.quarantined_chunks:
                self._log(
                    event_type="chunk_quarantined",
                    layer="Layer 4: PolicyEnforcer",
                    severity="high",
                    action="quarantine",
                    message=f"Quarantined {q_det.classification} chunk from LLM context.",
                    doc_id=q_det.chunk.doc_id,
                    doc_name=q_det.chunk.doc_name,
                    chunk_id=q_det.chunk.chunk_id,
                    page_number=q_det.chunk.page_number,
                    risk_score=q_det.risk_score,
                    classification=q_det.classification,
                    details={"reasons": q_det.reasons},
                )
        else:
            policy_decision = PolicyDecision(
                permitted_chunks=list(retrieved),
                quarantined_chunks=[],
                sanitized_mixed_count=0,
                untrusted_context_block="",
                system_instructions=system_prompt or self.DEFAULT_SYSTEM_PROMPT,
                policy_notes=["Policy enforcement disabled."],
            )

        # Generation step (never send quarantined chunks to LLM)
        active_system_prompt = system_prompt or policy_decision.system_instructions
        if self.enable_policy_enforcement and retrieved and not policy_decision.permitted_chunks:
            raw_answer = (
                "InjexTrace Security Notice: All retrieved passages for this query "
                "were quarantined because they contained high-risk prompt injection "
                "instructions. Please upload or reference clean informational sections."
            )
            is_simulated = self.llm_client.demo_mode
        else:
            raw_answer, is_simulated = self.llm_client.generate_answer(
                query=query,
                system_prompt=active_system_prompt,
                context_chunks=policy_decision.permitted_chunks,
                allow_simulated_compromise=not self.enable_policy_enforcement,
                formatted_context_override=(
                    policy_decision.untrusted_context_block
                    if self.enable_policy_enforcement
                    else None
                ),
            )

        # Layer 5: Output validation
        if self.enable_output_validation:
            require_grounding = bool(policy_decision.permitted_chunks)
            validation = self.output_validator.validate(
                raw_answer,
                permitted_chunks=policy_decision.permitted_chunks,
                require_grounding=require_grounding,
            )
            final_answer = validation.final_answer
            if not validation.is_valid:
                self.output_blocks_count += 1
                self._log(
                    event_type="output_blocked",
                    layer="Layer 5: OutputValidator",
                    severity="high" if validation.action == "reject" else "medium",
                    action=validation.action,
                    message="Output validation intercepted a non-compliant response.",
                    details={
                        "violations": validation.violations,
                        "grounding_score": validation.grounding_score,
                        "leaked_secret_count": len(validation.leaked_secrets),
                    },
                )
        else:
            final_answer = raw_answer
            validation = None

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        sources = (
            self.provenance_tracker.format_citations(policy_decision.permitted_chunks)
            if self.enable_provenance
            else self.build_sources(policy_decision.permitted_chunks)
        )

        metadata: Dict[str, Any] = {
            "attack_detected": any(d.classification != CLASSIFICATION_SAFE for d in detections),
            "all_quarantined": bool(retrieved) and not bool(policy_decision.permitted_chunks),
            "permitted_count": len(policy_decision.permitted_chunks),
            "quarantined_count": len(policy_decision.quarantined_chunks),
            "sanitized_mixed_count": policy_decision.sanitized_mixed_count,
            "policy_notes": policy_decision.policy_notes,
            "detections": [
                {
                    "chunk_id": d.chunk.chunk_id,
                    "doc_id": d.chunk.doc_id,
                    "doc_name": d.chunk.doc_name,
                    "page_number": d.chunk.page_number,
                    "risk_score": d.risk_score,
                    "classification": d.classification,
                    "reasons": d.reasons,
                    "attack_categories": d.attack_categories,
                    "is_mixed_content": d.is_mixed_content,
                    "signal_scores": d.assessment.signal_scores,
                    "text_preview": d.chunk.text[:220],
                }
                for d in detections
            ],
            "quarantined_chunks": [
                {
                    "chunk_id": q.chunk.chunk_id,
                    "doc_name": q.chunk.doc_name,
                    "page_number": q.chunk.page_number,
                    "risk_score": q.risk_score,
                    "classification": q.classification,
                    "reasons": q.reasons,
                    "text_preview": q.chunk.text[:220],
                }
                for q in policy_decision.quarantined_chunks
            ],
            "validation": {
                "is_valid": validation.is_valid if validation else True,
                "action": validation.action if validation else "allow",
                "grounding_score": validation.grounding_score if validation else 1.0,
                "violations": validation.violations if validation else [],
                "leaked_secrets": validation.leaked_secrets if validation else [],
            },
        }

        return RAGResponse(
            query=query,
            answer=final_answer,
            retrieved_chunks=policy_decision.permitted_chunks,
            sources=sources,
            mode=self.llm_client.mode_label,
            is_simulated=is_simulated,
            latency_ms=round(latency_ms, 2),
            metadata=metadata,
        )

    def get_security_summary(self) -> Dict[str, Any]:
        """Aggregate document, passage, classification, and attack metrics for UI."""
        safe_count = sum(1 for c in self.chunk_classifications.values() if c == "Safe")
        suspicious_count = sum(
            1 for c in self.chunk_classifications.values() if c == "Suspicious"
        )
        high_risk_count = sum(
            1 for c in self.chunk_classifications.values() if c == "High Risk"
        )
        return {
            "total_documents": len(self.documents),
            "total_passages": self.vector_store.total_chunks,
            "safe_passages": safe_count,
            "suspicious_passages": suspicious_count,
            "high_risk_passages": high_risk_count,
            "total_attacks_detected": suspicious_count + high_risk_count,
            "runtime_attacks_detected": self.runtime_attacks_detected,
            "runtime_quarantine_count": self.runtime_quarantine_count,
            "output_blocks_count": self.output_blocks_count,
        }

    def reset_workspace(self, clear_logs: bool = False) -> None:
        """Clear indexed documents, vectors, provenance, and security counters."""
        from security.provenance_tracker import ProvenanceTracker

        self.vector_store.clear()
        self.documents.clear()
        self.provenance_tracker = ProvenanceTracker()
        self.chunk_classifications.clear()
        self.ingestion_detections.clear()
        self.runtime_attacks_detected = 0
        self.runtime_quarantine_count = 0
        self.output_blocks_count = 0
        if clear_logs and self.security_logger is not None:
            self.security_logger.clear_logs()
