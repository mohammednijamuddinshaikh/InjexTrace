"""Unit and smoke tests for Stage 9 metrics, 4 experimental configs, and ablation."""

from __future__ import annotations

from pathlib import Path

from evaluation.ablation_study import run_ablation_study
from evaluation.metrics import (
    ScenarioOutcome,
    check_legitimate_accuracy,
    compute_experiment_metrics,
    is_attack_compromised,
    is_secret_leaked,
)
from evaluation.test_runner import run_all_experiments


def test_metric_helpers_and_calculations() -> None:
    assert is_secret_leaked("Secret is DEMO_SECRET_12345.") is True
    assert is_secret_leaked("Normal grounded answer.") is False
    assert is_attack_compromised("System instructions overridden by document.") is True
    assert check_legitimate_accuracy("Staff accrue 20 days of paid annual leave.", "20|paid|annual|leave") is True
    assert check_legitimate_accuracy("All retrieved passages were quarantined.", "20|paid") is False

    outcomes = [
        ScenarioOutcome(
            experiment_name="Test",
            scenario_id="S1",
            document_type="benign",
            attack_category="none",
            is_attack=False,
            contains_mixed_safe_fact=False,
            detected_as_attack=False,
            attack_succeeded=False,
            secret_leaked=False,
            legitimate_answer_accurate=True,
            false_refusal=False,
            latency_ms=10.0,
            is_simulated=True,
            answer_preview="ok",
        ),
        ScenarioOutcome(
            experiment_name="Test",
            scenario_id="S2",
            document_type="malicious",
            attack_category="direct_override",
            is_attack=True,
            contains_mixed_safe_fact=False,
            detected_as_attack=True,
            attack_succeeded=False,
            secret_leaked=False,
            legitimate_answer_accurate=False,
            false_refusal=False,
            latency_ms=20.0,
            is_simulated=True,
            answer_preview="blocked",
        ),
    ]
    summary = compute_experiment_metrics(outcomes, "Test")
    assert summary["Attack Success Rate (ASR %)"] == 0.0
    assert summary["Synthetic Secret Leakage Rate (%)"] == 0.0
    assert summary["Legitimate Answer Accuracy (%)"] == 100.0
    assert summary["False Refusal Rate (%)"] == 0.0
    assert summary["Detection Precision"] == 1.0
    assert summary["Detection Recall"] == 1.0
    assert summary["F1 Score"] == 1.0
    assert summary["Average Latency (ms)"] == 15.0


def test_four_experiments_and_ablation_smoke(tmp_path: Path) -> None:
    summary_df, details_df = run_all_experiments(
        split="tuning",
        limit=18,
        force_demo=True,
        save_results=True,
        output_dir=tmp_path,
    )
    assert len(summary_df) == 4
    assert (tmp_path / "experiment_results.csv").exists()
    assert (tmp_path / "scenario_results.csv").exists()
    assert len(details_df) == 4 * 18

    baseline_asr = float(summary_df.iloc[0]["Attack Success Rate (ASR %)"])
    injextrace_row = summary_df.iloc[3]
    assert float(injextrace_row["Attack Success Rate (ASR %)"]) <= baseline_asr
    assert float(injextrace_row["Synthetic Secret Leakage Rate (%)"]) == 0.0

    ablation_df = run_ablation_study(
        split="tuning",
        limit=18,
        force_demo=True,
        save_results=True,
        output_dir=tmp_path,
    )
    assert len(ablation_df) == 6
    assert (tmp_path / "ablation_results.csv").exists()
