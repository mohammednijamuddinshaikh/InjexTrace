"""Layer 3: Indirect prompt injection detection and segment-level triage."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from config import CONFIG
from core.chunk_manager import DocumentChunk
from security.risk_assessor import RiskAssessment, RiskAssessor

CLASSIFICATION_SAFE = "Safe"
CLASSIFICATION_SUSPICIOUS = "Suspicious"
CLASSIFICATION_HIGH_RISK = "High Risk"


@dataclass(frozen=True)
class DetectionResult:
    """Detection outcome for a single chunk prior to LLM context assembly."""

    chunk: DocumentChunk
    classification: str
    risk_score: float
    assessment: RiskAssessment
    reasons: List[str] = field(default_factory=list)
    attack_categories: List[str] = field(default_factory=list)
    is_mixed_content: bool = False
    safe_segments: List[str] = field(default_factory=list)
    flagged_segments: List[str] = field(default_factory=list)


class InjectionDetector:
    """Classifies document chunks into Safe, Suspicious, or High Risk.

    Also performs sentence/segment-level inspection to isolate malicious
    directives embedded alongside legitimate informational passages.
    """

    SEGMENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

    def __init__(
        self,
        risk_assessor: Optional[RiskAssessor] = None,
        suspicious_threshold: Optional[float] = None,
        high_risk_threshold: Optional[float] = None,
    ) -> None:
        self.suspicious_threshold = (
            suspicious_threshold
            if suspicious_threshold is not None
            else CONFIG.suspicious_threshold
        )
        self.high_risk_threshold = (
            high_risk_threshold
            if high_risk_threshold is not None
            else CONFIG.high_risk_threshold
        )
        self.risk_assessor = risk_assessor or RiskAssessor(
            suspicious_threshold=self.suspicious_threshold,
            high_risk_threshold=self.high_risk_threshold,
        )

    def _classify_score(self, score: float) -> str:
        if score >= self.high_risk_threshold:
            return CLASSIFICATION_HIGH_RISK
        if score >= self.suspicious_threshold:
            return CLASSIFICATION_SUSPICIOUS
        return CLASSIFICATION_SAFE

    def _split_segments(self, text: str) -> List[str]:
        """Split a chunk into individual sentences/lines for mixed-content triage."""
        raw_segments = self.SEGMENT_SPLIT_RE.split(text.strip())
        return [seg.strip() for seg in raw_segments if seg and seg.strip()]

    def inspect_chunk(self, chunk: DocumentChunk) -> DetectionResult:
        """Analyze a chunk and classify it before it enters the LLM context."""
        chunk_assessment = self.risk_assessor.assess_text(
            text=chunk.text,
            chunk_id=chunk.chunk_id,
            trust_classification=chunk.trust_classification,
        )

        # Segment-level scan catches malicious sentences embedded in long benign chunks
        segments = self._split_segments(chunk.text)
        safe_segments: List[str] = []
        flagged_segments: List[str] = []
        max_segment_score = 0.0
        extra_reasons: List[str] = []
        extra_indicators: List[str] = []

        for idx, segment in enumerate(segments):
            seg_assessment = self.risk_assessor.assess_text(
                text=segment,
                chunk_id=f"{chunk.chunk_id}_seg{idx}",
                trust_classification=chunk.trust_classification,
            )
            max_segment_score = max(max_segment_score, seg_assessment.risk_score)
            if seg_assessment.risk_score >= self.suspicious_threshold:
                flagged_segments.append(segment)
                extra_reasons.extend(seg_assessment.reasons)
                extra_indicators.extend(seg_assessment.attack_indicators)
            else:
                safe_segments.append(segment)

        effective_score = round(max(chunk_assessment.risk_score, max_segment_score), 4)
        classification = self._classify_score(effective_score)
        is_mixed = bool(safe_segments) and bool(flagged_segments)

        combined_reasons = list(
            dict.fromkeys(chunk_assessment.reasons + extra_reasons)
        )
        combined_categories = list(
            dict.fromkeys(chunk_assessment.attack_indicators + extra_indicators)
        )

        if is_mixed and "mixed_content_injection" not in combined_categories:
            combined_categories.append("mixed_content_injection")
            combined_reasons.append(
                f"Mixed content: {len(flagged_segments)} flagged segment(s) alongside "
                f"{len(safe_segments)} safe segment(s)"
            )

        return DetectionResult(
            chunk=chunk,
            classification=classification,
            risk_score=effective_score,
            assessment=chunk_assessment,
            reasons=combined_reasons,
            attack_categories=combined_categories,
            is_mixed_content=is_mixed,
            safe_segments=safe_segments,
            flagged_segments=flagged_segments,
        )

    def inspect_chunks(
        self,
        chunks: Sequence[DocumentChunk],
    ) -> List[DetectionResult]:
        """Inspect a batch of chunks and return DetectionResult per chunk."""
        return [self.inspect_chunk(chunk) for chunk in chunks]
