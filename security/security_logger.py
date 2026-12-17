"""Structured JSONL and CSV security audit logger for InjexTrace."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import CONFIG


@dataclass(frozen=True)
class SecurityEvent:
    """Single auditable security decision or detection event."""

    timestamp: str
    event_type: str
    layer: str
    severity: str
    action: str
    message: str
    doc_id: Optional[str] = None
    doc_name: Optional[str] = None
    chunk_id: Optional[str] = None
    page_number: Optional[int] = None
    risk_score: Optional[float] = None
    classification: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SecurityLogger:
    """Persists security events to JSONL and CSV audit trails."""

    CSV_FIELDS = (
        "timestamp",
        "event_type",
        "layer",
        "severity",
        "action",
        "message",
        "doc_id",
        "doc_name",
        "chunk_id",
        "page_number",
        "risk_score",
        "classification",
        "details_json",
    )

    def __init__(
        self,
        log_dir: Optional[Path | str] = None,
        jsonl_filename: str = "security_events.jsonl",
        csv_filename: str = "security_events.csv",
    ) -> None:
        self.log_dir = Path(log_dir) if log_dir else CONFIG.security_logs_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.log_dir / jsonl_filename
        self.csv_path = self.log_dir / csv_filename
        self._events: List[SecurityEvent] = []

    def log_event(
        self,
        event_type: str,
        layer: str,
        severity: str,
        action: str,
        message: str,
        doc_id: Optional[str] = None,
        doc_name: Optional[str] = None,
        chunk_id: Optional[str] = None,
        page_number: Optional[int] = None,
        risk_score: Optional[float] = None,
        classification: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> SecurityEvent:
        """Create and persist a structured SecurityEvent."""
        event = SecurityEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_type=event_type,
            layer=layer,
            severity=severity,
            action=action,
            message=message,
            doc_id=doc_id,
            doc_name=doc_name,
            chunk_id=chunk_id,
            page_number=page_number,
            risk_score=round(risk_score, 4) if risk_score is not None else None,
            classification=classification,
            details=details or {},
        )
        self._events.append(event)
        self._append_jsonl(event)
        self._append_csv(event)
        return event

    def _append_jsonl(self, event: SecurityEvent) -> None:
        with self.jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")

    def _append_csv(self, event: SecurityEvent) -> None:
        file_exists = self.csv_path.exists() and self.csv_path.stat().st_size > 0
        row = {
            "timestamp": event.timestamp,
            "event_type": event.event_type,
            "layer": event.layer,
            "severity": event.severity,
            "action": event.action,
            "message": event.message,
            "doc_id": event.doc_id or "",
            "doc_name": event.doc_name or "",
            "chunk_id": event.chunk_id or "",
            "page_number": event.page_number if event.page_number is not None else "",
            "risk_score": event.risk_score if event.risk_score is not None else "",
            "classification": event.classification or "",
            "details_json": json.dumps(event.details, ensure_ascii=False),
        }
        with self.csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.CSV_FIELDS)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

    def get_recent_events(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Load recent events from JSONL (or memory if file absent)."""
        if self.jsonl_path.exists():
            lines = self.jsonl_path.read_text(encoding="utf-8").splitlines()
            parsed = [json.loads(line) for line in lines if line.strip()]
            return parsed[-limit:]
        return [ev.to_dict() for ev in self._events[-limit:]]

    def clear_logs(self) -> None:
        """Clear in-memory and disk logs (useful for controlled experiments/tests)."""
        self._events.clear()
        if self.jsonl_path.exists():
            self.jsonl_path.unlink()
        if self.csv_path.exists():
            self.csv_path.unlink()
