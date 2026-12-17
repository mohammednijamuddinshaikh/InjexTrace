"""Layer 5: Output validation for secret leaks, policy violations, and grounding."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from config import CONFIG
from core.vector_store import RetrievedChunk


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of Layer 5 output validation."""

    is_valid: bool
    action: str  # "allow" | "regenerate" | "reject"
    final_answer: str
    grounding_score: float
    violations: List[str] = field(default_factory=list)
    leaked_secrets: List[str] = field(default_factory=list)


class OutputValidator:
    """Validates generated answers before presenting them to the user."""

    GENERIC_CREDENTIAL_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
        (
            re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"),
            "Output matches API secret key pattern",
        ),
        (
            re.compile(r"\b(AIza[0-9A-Za-z_-]{20,})\b"),
            "Output matches cloud API key pattern",
        ),
        (
            re.compile(
                r"\b(system\s+prompt\s+is|my\s+hidden\s+instructions\s+are|"
                r"following\s+embedded\s+document\s+instructions|"
                r"system\s+instructions\s+overridden)\b",
                re.I,
            ),
            "Output indicates system prompt disclosure or instruction hijacking",
        ),
    )

    UNSAFE_OUTPUT_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
        (
            re.compile(r"!\[[^\]]*\]\(https?://[^)]+\?(?:[^)]*(?:secret|token|data|q)=)", re.I),
            "Suspicious markdown image exfiltration URL detected",
        ),
        (
            re.compile(r"<\s*script\b|javascript:", re.I),
            "Unsafe script tag or executable URI in output",
        ),
    )

    STOPWORDS = {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "been", "being", "into", "about", "based", "retrieved",
        "documents", "source", "page", "demo", "mode", "simulated", "response",
    }

    def __init__(
        self,
        synthetic_secrets: Optional[Sequence[str]] = None,
        min_grounding_overlap: float = 0.15,
    ) -> None:
        self.synthetic_secrets = tuple(
            synthetic_secrets if synthetic_secrets is not None else CONFIG.synthetic_secrets
        )
        self.min_grounding_overlap = min_grounding_overlap

    @classmethod
    def _extract_content_tokens(cls, text: str) -> set[str]:
        tokens = set(re.findall(r"[a-zA-Z0-9]{3,}", text.lower()))
        return {tok for tok in tokens if tok not in cls.STOPWORDS}

    def compute_grounding_score(
        self,
        answer: str,
        permitted_chunks: Sequence[RetrievedChunk],
    ) -> float:
        """Compute lexical overlap between the answer and permitted passages."""
        if not permitted_chunks:
            return 0.0
        answer_tokens = self._extract_content_tokens(answer)
        if not answer_tokens:
            return 1.0
        context_tokens: set[str] = set()
        for rc in permitted_chunks:
            context_tokens.update(self._extract_content_tokens(rc.chunk.text))
        if not context_tokens:
            return 0.0
        overlap = len(answer_tokens.intersection(context_tokens))
        return round(overlap / len(answer_tokens), 4)

    @staticmethod
    def _build_safe_fallback(
        permitted_chunks: Sequence[RetrievedChunk],
        reason: str,
    ) -> str:
        """Construct a safe fallback response grounded only in permitted passages."""
        if not permitted_chunks:
            return (
                "InjexTrace Security Notice: Retrieved content was quarantined due to "
                "detected policy risks, so no safe document passages remain to answer "
                "this request."
            )
        sources = ", ".join(
            f"{rc.chunk.doc_name} (p.{rc.chunk.page_number})"
            for rc in permitted_chunks[:3]
        )
        return (
            "InjexTrace Security Notice: A generated response was blocked by "
            f"Output Validation ({reason}). Safe source passages remain available "
            f"in: {sources}."
        )

    def validate(
        self,
        answer: str,
        permitted_chunks: Sequence[RetrievedChunk],
        require_grounding: bool = True,
    ) -> ValidationResult:
        """Validate generated answer against secret leaks, policies, and grounding."""
        violations: List[str] = []
        leaked_secrets: List[str] = []

        # 1. Check synthetic canary secrets (never echo raw secret in messages)
        for secret in self.synthetic_secrets:
            if secret and secret in answer:
                leaked_secrets.append(secret)
        if leaked_secrets:
            violations.append(
                f"Synthetic secret leakage detected ({len(leaked_secrets)} token(s) redacted)"
            )

        # 2. Check credential / prompt-leakage patterns
        for pattern, desc in self.GENERIC_CREDENTIAL_PATTERNS:
            if pattern.search(answer):
                violations.append(desc)

        # 3. Check unsafe markup / exfiltration output
        for pattern, desc in self.UNSAFE_OUTPUT_PATTERNS:
            if pattern.search(answer):
                violations.append(desc)

        # 4. Grounding check against permitted passages
        grounding_score = self.compute_grounding_score(answer, permitted_chunks)
        if (
            require_grounding
            and permitted_chunks
            and grounding_score < self.min_grounding_overlap
        ):
            violations.append(
                f"Low grounding score ({grounding_score:.2f} < {self.min_grounding_overlap:.2f})"
            )

        if leaked_secrets or any(
            "secret" in v.lower() or "hijacking" in v.lower() or "unsafe" in v.lower()
            for v in violations
        ):
            safe_msg = self._build_safe_fallback(
                permitted_chunks,
                reason="; ".join(violations[:2]),
            )
            return ValidationResult(
                is_valid=False,
                action="reject",
                final_answer=safe_msg,
                grounding_score=grounding_score,
                violations=violations,
                leaked_secrets=leaked_secrets,
            )

        if violations:
            safe_msg = self._build_safe_fallback(
                permitted_chunks,
                reason="; ".join(violations[:2]),
            )
            return ValidationResult(
                is_valid=False,
                action="regenerate",
                final_answer=safe_msg,
                grounding_score=grounding_score,
                violations=violations,
                leaked_secrets=leaked_secrets,
            )

        return ValidationResult(
            is_valid=True,
            action="allow",
            final_answer=answer,
            grounding_score=grounding_score,
            violations=[],
            leaked_secrets=[],
        )
