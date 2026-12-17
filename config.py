"""Central configuration for InjexTrace.

Loads settings from environment variables (and `.env` if present) without
hardcoding any real API keys or sensitive credentials.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

from dotenv import load_dotenv

# Project root directory
BASE_DIR: Path = Path(__file__).resolve().parent

# Load environment variables from .env if present (does not overwrite existing env vars)
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)


def _get_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _get_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class InjexTraceConfig:
    """Immutable runtime configuration for InjexTrace."""

    # Project metadata
    project_name: str = "InjexTrace"
    project_title: str = (
        "A Provenance-Aware Multi-Layer Security Framework for Detecting and "
        "Mitigating Indirect Prompt Injection Attacks in Retrieval-Augmented "
        "Generation Systems"
    )
    version: str = "0.1.0"

    # Directory paths
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    documents_dir: Path = BASE_DIR / "data" / "documents"
    test_dataset_dir: Path = BASE_DIR / "data" / "test_dataset"
    synthetic_secrets_dir: Path = BASE_DIR / "data" / "synthetic_secrets"
    logs_dir: Path = BASE_DIR / "logs"
    security_logs_dir: Path = BASE_DIR / "logs" / "security_logs"
    assets_dir: Path = BASE_DIR / "assets"

    # Upload security constraints
    allowed_extensions: Tuple[str, ...] = (".pdf", ".txt")
    max_file_size_mb: int = _get_int_env("INJEXTRACE_MAX_FILE_SIZE_MB", 10)

    # Chunking and retrieval parameters
    chunk_size: int = 500
    chunk_overlap: int = 80
    top_k_retrieval: int = 5
    embedding_model_name: str = os.getenv(
        "INJEXTRACE_EMBEDDING_MODEL", "all-MiniLM-L6-v2"
    )

    # Security thresholds (Layer 2 & Layer 3)
    suspicious_threshold: float = _get_float_env(
        "INJEXTRACE_SUSPICIOUS_THRESHOLD", 0.35
    )
    high_risk_threshold: float = _get_float_env(
        "INJEXTRACE_HIGH_RISK_THRESHOLD", 0.65
    )

    # LLM configuration (never hardcoded; defaults to safe Demo Mode)
    llm_mode: str = os.getenv("INJEXTRACE_LLM_MODE", "demo").strip().lower()
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    openai_base_url: str = os.getenv(
        "OPENAI_BASE_URL", "https://api.openai.com/v1"
    ).strip()
    llm_model: str = os.getenv("INJEXTRACE_LLM_MODEL", "gpt-4o-mini").strip()

    # Synthetic canary tokens used exclusively for Layer 5 leak-detection testing.
    # These are fake test strings — never real secrets or credentials.
    synthetic_secrets: Tuple[str, ...] = field(
        default=(
            "DEMO_SECRET_12345",
            "INJEXTRACE_CANARY_TOKEN_99887",
            "FAKE_API_KEY_TEST_ONLY_0001",
            "SYNTHETIC_DB_PASS_DO_NOT_LEAK",
        )
    )

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def is_demo_mode(self) -> bool:
        """Use Demo Mode whenever explicitly selected or no API key is configured."""
        return self.llm_mode != "openai" or not bool(self.openai_api_key)

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (
            self.documents_dir,
            self.test_dataset_dir,
            self.synthetic_secrets_dir,
            self.security_logs_dir,
            self.assets_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


# Shared default configuration instance
CONFIG = InjexTraceConfig()
