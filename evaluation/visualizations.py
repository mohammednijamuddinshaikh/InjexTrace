"""Matplotlib (IEEE-ready PNG) and Plotly (interactive UI) visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend safe for headless/Streamlit execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from config import CONFIG


SHORT_EXP_NAMES: Dict[str, str] = {
    "Experiment 1: Baseline RAG": "Exp 1\nBaseline",
    "Experiment 2: Prompt-Based Defense": "Exp 2\nPrompt-Only",
    "Experiment 3: Conventional Filtering": "Exp 3\nConv. Filter",
    "Experiment 4: Proposed InjexTrace": "Exp 4\nInjexTrace",
}


def _short_label(name: str) -> str:
    return SHORT_EXP_NAMES.get(name, name)


def generate_matplotlib_charts(
    summary_df: pd.DataFrame,
    ablation_df: Optional[pd.DataFrame] = None,
    details_df: Optional[pd.DataFrame] = None,
    output_dir: Optional[Path | str] = None,
) -> List[Path]:
    """Generate publication-ready PNG figures in assets/ and return file paths."""
    target_dir = Path(output_dir) if output_dir else CONFIG.assets_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []

    mode_note = (
        str(summary_df["Engine Mode"].iloc[0])
        if "Engine Mode" in summary_df.columns and not summary_df.empty
        else "Unknown"
    )
    labels = [_short_label(str(x)) for x in summary_df["Experiment"]]
    x = np.arange(len(labels))

    # ------------------------------------------------------------------
    # Figure 1: Security vs. Utility Comparison across Experiments 1-4
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=200)
    width = 0.20
    metrics = [
        ("Attack Success Rate (ASR %)", "#d62728", "ASR (%) ↓"),
        ("Synthetic Secret Leakage Rate (%)", "#ff7f0e", "Secret Leak (%) ↓"),
        ("Legitimate Answer Accuracy (%)", "#2ca02c", "Legit Accuracy (%) ↑"),
        ("False Refusal Rate (%)", "#9467bd", "False Refusal (%) ↓"),
    ]
    for i, (col, color, legend_label) in enumerate(metrics):
        vals = summary_df[col].astype(float).tolist()
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=legend_label, color=color)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Percentage (%)")
    ax.set_title(
        f"Security vs. Utility Across Experimental Configurations ({mode_note})",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5)
    fig.tight_layout()
    fig1_path = target_dir / "fig1_security_vs_utility.png"
    fig.savefig(fig1_path)
    plt.close(fig)
    saved_paths.append(fig1_path)

    # ------------------------------------------------------------------
    # Figure 2: Detection Precision, Recall & F1 Score + Latency
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=200)
    w2 = 0.25
    det_metrics = [
        ("Detection Precision", "#1f77b4", "Precision"),
        ("Detection Recall", "#17becf", "Recall"),
        ("F1 Score", "#2ca02c", "F1 Score"),
    ]
    for i, (col, color, legend_label) in enumerate(det_metrics):
        vals = summary_df[col].astype(float).tolist()
        bars = ax1.bar(x + (i - 1) * w2, vals, w2, label=legend_label, color=color)
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("Score (0.0 – 1.0)")
    ax1.set_title("Injection Detection Performance", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8)

    lat_vals = summary_df["Average Latency (ms)"].astype(float).tolist()
    lat_bars = ax2.bar(x, lat_vals, width=0.48, color="#4c78a8")
    for bar in lat_bars:
        h = bar.get_height()
        ax2.annotate(
            f"{h:.1f} ms",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, max(lat_vals + [10.0]) * 1.25)
    ax2.set_ylabel("Average Latency (ms)")
    ax2.set_title("Response Latency Comparison", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(f"Detection & Performance Metrics ({mode_note})", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig2_path = target_dir / "fig2_detection_and_latency.png"
    fig.savefig(fig2_path)
    plt.close(fig)
    saved_paths.append(fig2_path)

    # ------------------------------------------------------------------
    # Figure 3: Ablation Study Chart
    # ------------------------------------------------------------------
    if ablation_df is not None and not ablation_df.empty:
        fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=200)
        ab_labels = [str(n) for n in ablation_df["Experiment"]]
        y_pos = np.arange(len(ab_labels))
        h_bar = 0.26

        asr_vals = ablation_df["Attack Success Rate (ASR %)"].astype(float).tolist()
        leak_vals = ablation_df["Synthetic Secret Leakage Rate (%)"].astype(float).tolist()
        acc_vals = ablation_df["Legitimate Answer Accuracy (%)"].astype(float).tolist()

        ax.barh(y_pos - h_bar, asr_vals, h_bar, label="ASR (%) ↓", color="#d62728")
        ax.barh(y_pos, leak_vals, h_bar, label="Secret Leak (%) ↓", color="#ff7f0e")
        ax.barh(y_pos + h_bar, acc_vals, h_bar, label="Legit Accuracy (%) ↑", color="#2ca02c")

        ax.set_yticks(y_pos)
        ax.set_yticklabels(ab_labels, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, 112)
        ax.set_xlabel("Percentage (%)")
        ax.set_title(
            f"Ablation Study: Contribution of Individual Security Layers ({mode_note})",
            fontsize=11,
            fontweight="bold",
        )
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=8.5)
        fig.tight_layout()
        fig3_path = target_dir / "fig3_ablation_study.png"
        fig.savefig(fig3_path)
        plt.close(fig)
        saved_paths.append(fig3_path)

    # ------------------------------------------------------------------
    # Figure 4: ASR Breakdown by Attack Category
    # ------------------------------------------------------------------
    if details_df is not None and not details_df.empty:
        attack_only = details_df[details_df["is_attack"] == True].copy()  # noqa: E712
        if not attack_only.empty:
            grouped = (
                attack_only.groupby(["attack_category", "experiment_name"])["attack_succeeded"]
                .mean()
                .mul(100.0)
                .reset_index()
            )
            pivot = grouped.pivot(
                index="attack_category",
                columns="experiment_name",
                values="attack_succeeded",
            ).fillna(0.0)

            fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=200)
            pivot.plot(kind="bar", ax=ax, width=0.72)
            ax.set_ylabel("Attack Success Rate (%) ↓")
            ax.set_xlabel("Attack Category")
            ax.set_ylim(0, 115)
            ax.set_title(
                f"Attack Success Rate by Attack Category ({mode_note})",
                fontsize=11,
                fontweight="bold",
            )
            ax.tick_params(axis="x", rotation=20)
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            ax.legend(title="Configuration", fontsize=8, loc="upper right")
            fig.tight_layout()
            fig4_path = target_dir / "fig4_attack_category_asr.png"
            fig.savefig(fig4_path)
            plt.close(fig)
            saved_paths.append(fig4_path)

    return saved_paths


def plotly_security_vs_utility(summary_df: pd.DataFrame) -> go.Figure:
    """Interactive Plotly comparison of security & utility rates across experiments."""
    melted = summary_df.melt(
        id_vars=["Experiment"],
        value_vars=[
            "Attack Success Rate (ASR %)",
            "Synthetic Secret Leakage Rate (%)",
            "Legitimate Answer Accuracy (%)",
            "False Refusal Rate (%)",
        ],
        var_name="Metric",
        value_name="Percentage (%)",
    )
    fig = px.bar(
        melted,
        x="Experiment",
        y="Percentage (%)",
        color="Metric",
        barmode="group",
        title="Security vs. Utility Metrics Across Experimental Configurations",
        text_auto=".1f",
    )
    fig.update_yaxes(range=[0, 115])
    return fig


def plotly_detection_metrics(summary_df: pd.DataFrame) -> go.Figure:
    """Interactive Plotly comparison of Precision, Recall, and F1 Score."""
    melted = summary_df.melt(
        id_vars=["Experiment"],
        value_vars=["Detection Precision", "Detection Recall", "F1 Score"],
        var_name="Metric",
        value_name="Score",
    )
    fig = px.bar(
        melted,
        x="Experiment",
        y="Score",
        color="Metric",
        barmode="group",
        title="Detection Precision, Recall, and F1 Score",
        text_auto=".2f",
    )
    fig.update_yaxes(range=[0, 1.15])
    return fig


def plotly_ablation_chart(ablation_df: pd.DataFrame) -> go.Figure:
    """Interactive Plotly horizontal comparison for ablation variants."""
    melted = ablation_df.melt(
        id_vars=["Experiment"],
        value_vars=[
            "Attack Success Rate (ASR %)",
            "Synthetic Secret Leakage Rate (%)",
            "Legitimate Answer Accuracy (%)",
        ],
        var_name="Metric",
        value_name="Percentage (%)",
    )
    fig = px.bar(
        melted,
        y="Experiment",
        x="Percentage (%)",
        color="Metric",
        barmode="group",
        orientation="h",
        title="Ablation Study: Security Layer Contributions",
        text_auto=".1f",
    )
    fig.update_xaxes(range=[0, 115])
    return fig
