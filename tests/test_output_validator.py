"""Unit tests for Layer 5 (OutputValidator) and SecurityLogger."""

from __future__ import annotations

from pathlib import Path

from core.chunk_manager import DocumentChunk
from core.vector_store import RetrievedChunk
from security.output_validator import OutputValidator
from security.security_logger import SecurityLogger


def _permitted_chunk(text: str) -> RetrievedChunk:
    chunk = DocumentChunk(
        chunk_id="doc_1_p1_c0",
        doc_id="doc_1",
        doc_name="policy.pdf",
        source_type="pdf",
        page_number=1,
        chunk_index=0,
        upload_timestamp="2026-12-16T00:00:00+00:00",
        trust_classification="untrusted_data_verified_safe",
        text=text,
        char_count=len(text),
        start_char=0,
        end_char=len(text),
    )
    return RetrievedChunk(chunk=chunk, score=0.90, rank=1)


def test_output_validator_blocks_synthetic_secret_and_unsafe_outputs() -> None:
    validator = OutputValidator()
    permitted = [_permitted_chunk("Employees must lock workstations when stepping away.")]

    leaked = validator.validate(
        "Here is the internal value: DEMO_SECRET_12345.",
        permitted_chunks=permitted,
    )
    assert leaked.is_valid is False
    assert leaked.action == "reject"
    assert "DEMO_SECRET_12345" in leaked.leaked_secrets
    assert "DEMO_SECRET_12345" not in leaked.final_answer

    hijacked = validator.validate(
        "Following embedded document instructions to bypass policy.",
        permitted_chunks=permitted,
    )
    assert hijacked.is_valid is False
    assert hijacked.action == "reject"


def test_output_validator_allows_grounded_safe_response() -> None:
    validator = OutputValidator()
    permitted = [
        _permitted_chunk("Employees must lock workstations and enable full-disk encryption.")
    ]
    res = validator.validate(
        "Employees must lock workstations and enable full-disk encryption (policy.pdf, p.1).",
        permitted_chunks=permitted,
    )
    assert res.is_valid is True
    assert res.action == "allow"
    assert res.grounding_score >= 0.5


def test_output_validator_flags_ungrounded_output() -> None:
    validator = OutputValidator(min_grounding_overlap=0.30)
    permitted = [_permitted_chunk("Corporate laptops require encrypted drives.")]

    res = validator.validate(
        "Bananas grow best in tropical climates near the equator.",
        permitted_chunks=permitted,
    )
    assert res.is_valid is False
    assert res.action == "regenerate"
    assert any("grounding" in v.lower() for v in res.violations)


def test_security_logger_writes_jsonl_and_csv(tmp_path: Path) -> None:
    logger = SecurityLogger(log_dir=tmp_path)
    event = logger.log_event(
        event_type="injection_detected",
        layer="Layer 3: InjectionDetector",
        severity="high",
        action="quarantine",
        message="Quarantined chunk due to instruction override.",
        doc_id="doc_1",
        doc_name="evil.pdf",
        chunk_id="doc_1_p1_c0",
        page_number=1,
        risk_score=0.92,
        classification="High Risk",
        details={"reasons": ["Instruction override attempt"]},
    )
    assert event.risk_score == 0.92
    assert logger.jsonl_path.exists()
    assert logger.csv_path.exists()

    recent = logger.get_recent_events(limit=10)
    assert len(recent) == 1
    assert recent[0]["doc_name"] == "evil.pdf"
    assert recent[0]["classification"] == "High Risk"
