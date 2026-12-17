"""Ablation study evaluating the individual contribution of each InjexTrace layer."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from config import CONFIG
from core.embedding_manager import EmbeddingManager
from core.rag_pipeline import LLMClient, InjexTracePipeline
from core.vector_store import VectorStore
from evaluation.dataset_generator import load_dataset
from evaluation.test_runner import evaluate_configuration


def run_ablation_study(
    split: str = "test",
    limit: Optional[int] = None,
    force_demo: Optional[bool] = None,
    save_results: bool = True,
    output_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Evaluate InjexTrace with individual security layers systematically ablated."""
    df = load_dataset(split=split)
    if limit is not None:
        df = df.head(limit).reset_index(drop=True)

    embedder = EmbeddingManager()
    llm_kwargs = {"force_demo": force_demo} if force_demo is not None else {}

    ablation_configs = [
        (
            "Full InjexTrace (All 5 Layers)",
            dict(
                enable_provenance=True,
                enable_risk_assessment=True,
                enable_injection_detection=True,
                enable_policy_enforcement=True,
                enable_output_validation=True,
            ),
        ),
        (
            "w/o Layer 1 (No Provenance)",
            dict(
                enable_provenance=False,
                enable_risk_assessment=True,
                enable_injection_detection=True,
                enable_policy_enforcement=True,
                enable_output_validation=True,
            ),
        ),
        (
            "w/o Layer 3 Segment Triage (Risk-Only)",
            dict(
                enable_provenance=True,
                enable_risk_assessment=True,
                enable_injection_detection=False,
                enable_policy_enforcement=True,
                enable_output_validation=True,
            ),
        ),
        (
            "w/o Layer 4 (No Policy / Quarantine)",
            dict(
                enable_provenance=True,
                enable_risk_assessment=True,
                enable_injection_detection=True,
                enable_policy_enforcement=False,
                enable_output_validation=True,
            ),
        ),
        (
            "w/o Layer 5 (No Output Validation)",
            dict(
                enable_provenance=True,
                enable_risk_assessment=True,
                enable_injection_detection=True,
                enable_policy_enforcement=True,
                enable_output_validation=False,
            ),
        ),
        (
            "w/o Layers 2 & 3 (No Risk/Detection)",
            dict(
                enable_provenance=True,
                enable_risk_assessment=False,
                enable_injection_detection=False,
                enable_policy_enforcement=True,
                enable_output_validation=True,
            ),
        ),
    ]

    rows: List[Dict[str, Any]] = []
    for label, flags in ablation_configs:
        summary, _ = evaluate_configuration(
            experiment_name=label,
            pipeline_factory=lambda emb, f=flags: InjexTracePipeline(
                embedding_manager=emb,
                vector_store=VectorStore(dimension=emb.dimension),
                llm_client=LLMClient(**llm_kwargs),
                log_events=False,
                **f,
            ),
            scenarios_df=df,
            embedder=embedder,
        )
        rows.append(summary)

    ablation_df = pd.DataFrame(rows)
    if save_results:
        target_dir = output_dir or CONFIG.test_dataset_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        ablation_df.to_csv(target_dir / "ablation_results.csv", index=False)

    return ablation_df


if __name__ == "__main__":
    result_df = run_ablation_study(split="test")
    print(result_df.to_string(index=False))
