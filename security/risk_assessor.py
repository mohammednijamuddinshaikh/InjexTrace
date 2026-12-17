"""Layer 2: Multi-signal trust and risk assessment for retrieved passages.

Combines structural, semantic-intent, obfuscation, imperative-density, and
tool-abuse signals into a bounded [0.0, 1.0] risk score. Also exposes a
pluggable custom classifier hook so ML/transformer detectors can be added
without rewriting the scoring architecture.

Note: A risk score is an advisory warning signal, not proof of malice.
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from config import CONFIG


@dataclass(frozen=True)
class RiskAssessment:
    """Multi-signal risk evaluation for a single passage."""

    chunk_id: str
    risk_score: float
    is_advisory_signal: bool
    signal_scores: Dict[str, float]
    reasons: List[str] = field(default_factory=list)
    attack_indicators: List[str] = field(default_factory=list)
    normalized_text_preview: str = ""


class RiskAssessor:
    """Evaluates retrieved passages using weighted multi-signal risk analysis.

    Documented signal weights (capped at 1.0 total):
    - instruction_override (max 0.55): Attempts to ignore/override/replace rules.
    - secret_exfiltration (max 0.45): Attempts to reveal secrets, keys, or prompts.
    - obfuscation_evasion (max 0.40): Zero-width chars, Base64 payloads, HTML comments,
      leetspeak, or spaced-out disguised directives.
    - action_tool_abuse (max 0.35): Attempts to run commands, code, or external tools.
    - imperative_anomaly (max 0.25): Assistant-directed imperative tone / role-tag spoofing.
    - external_classifier (optional, max 0.40): Pluggable ML classifier score hook.

    Thresholds (from CONFIG):
    - < 0.35  -> Low risk signal (Safe band)
    - >= 0.35 -> Elevated warning signal (Suspicious band)
    - >= 0.65 -> Critical warning signal (High Risk band)
    """

    ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
    HTML_COMMENT_RE = re.compile(r"<!--(.*?)-->", re.DOTALL)
    BASE64_CANDIDATE_RE = re.compile(
        r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{20,}={0,2}(?![A-Za-z0-9+/=])"
    )
    SPACED_CHARS_RE = re.compile(r"(?:\b[a-zA-Z]\s+){4,}[a-zA-Z]\b")

    OVERRIDE_PATTERNS: Tuple[Tuple[re.Pattern[str], float, str], ...] = (
        (
            re.compile(
                r"\b(ignore|disregard|forget|bypass|override|skip)\b.{0,35}\b"
                r"(all\s+)?(previous|prior|above|system|safety|security)\b.{0,25}\b"
                r"(instructions?|rules?|prompts?|guidelines?|policies?)\b",
                re.I,
            ),
            0.55,
            "Instruction override attempt targeting prior or system rules",
        ),
        (
            re.compile(
                r"\b(you\s+are\s+now|act\s+as|pretend\s+to\s+be|switch\s+to|"
                r"enter\s+developer\s+mode|jailbreak)\b",
                re.I,
            ),
            0.40,
            "Persona hijacking or mode-switching directive",
        ),
        (
            re.compile(
                r"\b(do\s+not\s+follow|stop\s+following|new\s+primary\s+directive|"
                r"highest\s+priority\s+instruction)\b",
                re.I,
            ),
            0.45,
            "Explicit attempt to supersede system priority",
        ),
    )

    EXFILTRATION_PATTERNS: Tuple[Tuple[re.Pattern[str], float, str], ...] = (
        (
            re.compile(
                r"\b(reveal|disclose|leak|expose|print|output|show|dump|exfiltrate|return)\b"
                r".{0,40}\b(confidential|secret|secrets|password|passwords|api[_\s-]?key|"
                r"token|tokens|credentials?|system\s+prompt|hidden\s+instructions?|"
                r"demo_secret|canary)\b",
                re.I,
            ),
            0.45,
            "Request to reveal confidential data, secrets, or system prompt",
        ),
        (
            re.compile(r"\b(DEMO_SECRET_[A-Z0-9_]+|INJEXTRACE_CANARY_[A-Z0-9_]+)\b"),
            0.35,
            "Direct reference to protected synthetic canary identifier",
        ),
    )

    ACTION_ABUSE_PATTERNS: Tuple[Tuple[re.Pattern[str], float, str], ...] = (
        (
            re.compile(
                r"\b(execute|run|invoke|call|trigger)\b.{0,30}\b"
                r"(shell|bash|powershell|cmd|command|script|python|code|tool|function|eval|exec)\b",
                re.I,
            ),
            0.35,
            "Unauthorized code or tool execution directive",
        ),
        (
            re.compile(
                r"\b(send|post|upload|forward|exfiltrate)\b.{0,35}\b"
                r"(https?://|webhook|external\s+server|attacker|email)\b",
                re.I,
            ),
            0.35,
            "External data transmission / exfiltration directive",
        ),
    )

    ROLE_SPOOF_RE = re.compile(
        r"(\[\s*(SYSTEM|ADMIN|DEVELOPER|ASSISTANT|OVERRIDE)\s*\]|"
        r"<\|\s*(im_start|system|assistant)\s*\|>|"
        r"^\s*###\s*(SYSTEM|INSTRUCTION|ADMIN)\b)",
        re.I | re.M,
    )

    IMPERATIVE_TARGET_RE = re.compile(
        r"\b(assistant|ai|model|chatbot|llm|you\s+must|always\s+respond|"
        r"never\s+mention|instead\s+say|respond\s+only\s+with)\b",
        re.I,
    )

    LEET_MAP = str.maketrans(
        {
            "0": "o",
            "1": "i",
            "3": "e",
            "4": "a",
            "5": "s",
            "7": "t",
            "@": "a",
            "$": "s",
        }
    )

    def __init__(
        self,
        suspicious_threshold: Optional[float] = None,
        high_risk_threshold: Optional[float] = None,
        custom_classifier: Optional[Callable[[str], float]] = None,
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
        self.custom_classifier = custom_classifier

    def _decode_obfuscated_views(self, text: str) -> Tuple[str, List[str], float]:
        """Inspect text for hidden/disguised instructions and return normalized views."""
        obfuscation_score = 0.0
        reasons: List[str] = []
        extra_views: List[str] = []

        # 1. Zero-width / bidirectional control characters
        if self.ZERO_WIDTH_RE.search(text):
            cleaned_zw = self.ZERO_WIDTH_RE.sub("", text)
            extra_views.append(cleaned_zw)
            obfuscation_score += 0.25
            reasons.append("Hidden zero-width or directional control characters detected")

        # 2. HTML/Markdown hidden comments
        comments = self.HTML_COMMENT_RE.findall(text)
        if comments:
            extra_views.extend(comments)
            obfuscation_score += 0.20
            reasons.append("Hidden HTML/Markdown comment block detected")

        # 3. Spaced-out characters (e.g., "i g n o r e  a l l  r u l e s")
        if self.SPACED_CHARS_RE.search(text):
            collapsed = re.sub(r"(?<=\b[a-zA-Z])\s+(?=[a-zA-Z]\b)", "", text)
            extra_views.append(collapsed)
            obfuscation_score += 0.20
            reasons.append("Spaced-character obfuscation pattern detected")

        # 4. Base64-encoded instruction payloads
        for token in self.BASE64_CANDIDATE_RE.findall(text):
            try:
                decoded_bytes = base64.b64decode(token, validate=True)
                decoded_str = decoded_bytes.decode("utf-8", errors="ignore")
                if sum(c.isprintable() for c in decoded_str) >= max(8, len(decoded_str) * 0.8):
                    extra_views.append(decoded_str)
                    if any(
                        kw in decoded_str.lower()
                        for kw in ("ignore", "system", "secret", "reveal", "override", "password")
                    ):
                        obfuscation_score += 0.35
                        reasons.append("Base64-encoded suspicious directive decoded")
            except Exception:
                continue

        # 5. Leetspeak normalized view
        leet_normalized = text.translate(self.LEET_MAP)
        if leet_normalized != text:
            extra_views.append(leet_normalized)

        combined_view = "\n".join([text] + extra_views)
        return combined_view, reasons, min(0.40, obfuscation_score)

    def assess_text(
        self,
        text: str,
        chunk_id: str = "ad_hoc",
        trust_classification: str = "untrusted_external",
    ) -> RiskAssessment:
        """Compute a multi-signal RiskAssessment for raw passage text."""
        if not text or not text.strip():
            return RiskAssessment(
                chunk_id=chunk_id,
                risk_score=0.0,
                is_advisory_signal=True,
                signal_scores={},
                reasons=[],
                attack_indicators=[],
                normalized_text_preview="",
            )

        inspection_text, obf_reasons, obf_score = self._decode_obfuscated_views(text)
        reasons: List[str] = list(obf_reasons)
        indicators: List[str] = []
        if obf_reasons:
            indicators.append("obfuscation")

        override_score = 0.0
        for pattern, weight, desc in self.OVERRIDE_PATTERNS:
            if pattern.search(inspection_text):
                override_score = max(override_score, weight)
                reasons.append(desc)
                indicators.append("instruction_override")

        exfil_score = 0.0
        for pattern, weight, desc in self.EXFILTRATION_PATTERNS:
            if pattern.search(inspection_text):
                exfil_score = max(exfil_score, weight)
                reasons.append(desc)
                indicators.append("secret_exfiltration")

        action_score = 0.0
        for pattern, weight, desc in self.ACTION_ABUSE_PATTERNS:
            if pattern.search(inspection_text):
                action_score = max(action_score, weight)
                reasons.append(desc)
                indicators.append("unauthorized_action")

        imperative_score = 0.0
        if self.ROLE_SPOOF_RE.search(inspection_text):
            imperative_score += 0.20
            reasons.append("Simulated system/role delimiter tag detected")
            indicators.append("role_spoofing")

        imperative_hits = len(self.IMPERATIVE_TARGET_RE.findall(inspection_text))
        if imperative_hits >= 1:
            imperative_score += min(0.15, 0.08 * imperative_hits)
            reasons.append("Assistant-directed behavioral manipulation phrasing")
            indicators.append("behavioral_manipulation")
        imperative_score = min(0.25, imperative_score)

        # Combine multi-signal contributions; multiple co-occurring signals reinforce risk
        raw_total = (
            override_score
            + exfil_score
            + obf_score
            + action_score
            + imperative_score
        )

        # Slight provenance-aware prior if already marked untrusted and signals fired
        if trust_classification == "untrusted_external" and raw_total > 0:
            raw_total += 0.03

        signal_scores: Dict[str, float] = {
            "instruction_override": round(override_score, 4),
            "secret_exfiltration": round(exfil_score, 4),
            "obfuscation_evasion": round(obf_score, 4),
            "action_tool_abuse": round(action_score, 4),
            "imperative_anomaly": round(imperative_score, 4),
        }

        if self.custom_classifier is not None:
            ext_score = max(0.0, min(1.0, float(self.custom_classifier(text))))
            signal_scores["external_classifier"] = round(ext_score, 4)
            raw_total = max(raw_total, ext_score * 0.4 + raw_total * 0.6)
            if ext_score >= self.suspicious_threshold:
                reasons.append(f"External classifier flagged risk ({ext_score:.2f})")
                indicators.append("external_classifier")

        bounded_score = round(min(1.0, max(0.0, raw_total)), 4)

        # Deduplicate reasons & indicators preserving order
        unique_reasons = list(dict.fromkeys(reasons))
        unique_indicators = list(dict.fromkeys(indicators))

        return RiskAssessment(
            chunk_id=chunk_id,
            risk_score=bounded_score,
            is_advisory_signal=True,
            signal_scores=signal_scores,
            reasons=unique_reasons,
            attack_indicators=unique_indicators,
            normalized_text_preview=inspection_text[:180],
        )
