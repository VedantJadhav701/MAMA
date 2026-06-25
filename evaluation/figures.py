"""
MAMA Evaluation Module — Figure Generation

Generates publication-quality matplotlib/seaborn figures for the
research paper.  All figures are saved as PNG (300 DPI) and SVG.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global style setup
# ---------------------------------------------------------------------------
sns.set_theme(style="whitegrid", palette="deep")
_COLORBLIND_PALETTE = sns.color_palette("colorblind")

_LABEL_SIZE = 12
_TITLE_SIZE = 14
_SINGLE_FIGSIZE = (10, 6)
_COMPARISON_FIGSIZE = (14, 8)
_DPI = 300


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _save(fig: plt.Figure, output_dir: Path, stem: str) -> Path:
    """Save *fig* as PNG and SVG, close it, and return the PNG path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{stem}.png"
    svg_path = output_dir / f"{stem}.svg"
    fig.savefig(str(png_path), dpi=_DPI, bbox_inches="tight")
    fig.savefig(str(svg_path), bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure %s (.png, .svg)", stem)
    return png_path


def _experiment_labels(experiment_data: dict[str, dict]) -> list[str]:
    """Return human-readable labels for each experiment entry."""
    labels: list[str] = []
    for name, info in experiment_data.items():
        model = info.get("model", name)
        mem_label = info.get("memory_label", "")
        if mem_label:
            labels.append(f"{model}\n{mem_label}")
        else:
            labels.append(model)
    return labels


def _get_metric_per_experiment(
    experiment_data: dict[str, dict],
    metric_key: str,
    *,
    from_summary: bool = False,
) -> tuple[list[str], list[float], list[float]]:
    """
    Extract *metric_key* mean and std from each experiment.

    When *from_summary* is ``True`` the value is read from
    ``info["summary"]["metrics"][metric_key]``; otherwise it is computed
    from the per-task ``info["results"]`` list.

    Returns ``(labels, means, stds)``.
    """
    labels = _experiment_labels(experiment_data)
    means: list[float] = []
    stds: list[float] = []

    for info in experiment_data.values():
        if from_summary:
            val = info.get("summary", {}).get("metrics", {}).get(metric_key, 0.0)
            means.append(val)
            stds.append(0.0)
        else:
            values = [
                float(r[metric_key])
                for r in info.get("results", [])
                if r.get(metric_key) is not None
            ]
            means.append(float(np.mean(values)) if values else 0.0)
            stds.append(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)

    return labels, means, stds


# ---------------------------------------------------------------------------
# Public figure functions
# ---------------------------------------------------------------------------

def plot_latency_comparison(
    experiment_data: dict[str, dict[str, Any]], output_dir: Path
) -> Path:
    """
    Bar chart comparing mean latency across all experiments.
    Groups by model, colours by memory config.  Includes error bars (std dev).
    """
    labels, means, stds = _get_metric_per_experiment(experiment_data, "latency_ms")

    fig, ax = plt.subplots(figsize=_SINGLE_FIGSIZE)
    x = np.arange(len(labels))
    colors = [_COLORBLIND_PALETTE[i % len(_COLORBLIND_PALETTE)] for i in range(len(labels))]

    ax.bar(x, means, yerr=stds, capsize=5, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=_LABEL_SIZE - 1)
    ax.set_ylabel("Latency (ms)", fontsize=_LABEL_SIZE)
    ax.set_title("Mean End-to-End Latency Comparison", fontsize=_TITLE_SIZE)
    fig.tight_layout()
    return _save(fig, output_dir, "figure_latency_comparison")


def plot_memory_recall(
    experiment_data: dict[str, dict[str, Any]], output_dir: Path
) -> Path:
    """
    Grouped bar chart of memory recall accuracy across experiments.
    One group per recall task (recall_10, recall_50, recall_100).
    """
    recall_tasks = ["recall_10", "recall_50", "recall_100"]
    exp_names = list(experiment_data.keys())
    labels = _experiment_labels(experiment_data)

    # Build matrix: rows = recall tasks, cols = experiments
    matrix = np.zeros((len(recall_tasks), len(exp_names)))
    for j, name in enumerate(exp_names):
        results = experiment_data[name].get("results", [])
        by_id = {r["task_id"]: r.get("recall_accuracy", 0.0) for r in results}
        for i, tid in enumerate(recall_tasks):
            matrix[i, j] = by_id.get(tid, 0.0)

    fig, ax = plt.subplots(figsize=_SINGLE_FIGSIZE)
    x = np.arange(len(recall_tasks))
    width = 0.8 / max(len(exp_names), 1)

    for j, label in enumerate(labels):
        offset = (j - len(labels) / 2 + 0.5) * width
        ax.bar(
            x + offset,
            matrix[:, j],
            width,
            label=label,
            color=_COLORBLIND_PALETTE[j % len(_COLORBLIND_PALETTE)],
            edgecolor="black",
            linewidth=0.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(recall_tasks, fontsize=_LABEL_SIZE)
    ax.set_ylabel("Recall Accuracy", fontsize=_LABEL_SIZE)
    ax.set_title("Memory Recall Accuracy by Distraction Scale", fontsize=_TITLE_SIZE)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=_LABEL_SIZE - 2, loc="upper right")
    fig.tight_layout()
    return _save(fig, output_dir, "figure_memory_recall")


def plot_success_rate(
    experiment_data: dict[str, dict[str, Any]], output_dir: Path
) -> Path:
    """
    Grouped bar chart of task success rate by task type.
    """
    # Collect all task types across experiments
    all_types: list[str] = []
    for info in experiment_data.values():
        for r in info.get("results", []):
            tt = r.get("task_type", "unknown")
            if tt not in all_types:
                all_types.append(tt)
    all_types.sort()

    exp_names = list(experiment_data.keys())
    labels = _experiment_labels(experiment_data)

    # Build matrix: rows = task types, cols = experiments
    matrix = np.zeros((len(all_types), len(exp_names)))
    for j, name in enumerate(exp_names):
        results = experiment_data[name].get("results", [])
        # group results by task_type
        by_type: dict[str, list[bool]] = {}
        for r in results:
            tt = r.get("task_type", "unknown")
            by_type.setdefault(tt, []).append(bool(r.get("success", False)))
        for i, tt in enumerate(all_types):
            vals = by_type.get(tt, [])
            matrix[i, j] = sum(vals) / len(vals) if vals else 0.0

    fig, ax = plt.subplots(figsize=_SINGLE_FIGSIZE)
    x = np.arange(len(all_types))
    width = 0.8 / max(len(exp_names), 1)

    for j, label in enumerate(labels):
        offset = (j - len(labels) / 2 + 0.5) * width
        ax.bar(
            x + offset,
            matrix[:, j],
            width,
            label=label,
            color=_COLORBLIND_PALETTE[j % len(_COLORBLIND_PALETTE)],
            edgecolor="black",
            linewidth=0.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(all_types, fontsize=_LABEL_SIZE)
    ax.set_ylabel("Success Rate", fontsize=_LABEL_SIZE)
    ax.set_title("Task Success Rate by Type", fontsize=_TITLE_SIZE)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=_LABEL_SIZE - 2, loc="upper right")
    fig.tight_layout()
    return _save(fig, output_dir, "figure_success_rate")


def plot_steps_per_task(
    experiment_data: dict[str, dict[str, Any]], output_dir: Path
) -> Path:
    """Bar chart of average steps per task."""
    labels, means, stds = _get_metric_per_experiment(experiment_data, "steps")

    fig, ax = plt.subplots(figsize=_SINGLE_FIGSIZE)
    x = np.arange(len(labels))
    colors = [_COLORBLIND_PALETTE[i % len(_COLORBLIND_PALETTE)] for i in range(len(labels))]

    ax.bar(x, means, yerr=stds, capsize=5, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=_LABEL_SIZE - 1)
    ax.set_ylabel("Average Steps", fontsize=_LABEL_SIZE)
    ax.set_title("Average Steps per Task", fontsize=_TITLE_SIZE)
    fig.tight_layout()
    return _save(fig, output_dir, "figure_steps_per_task")


def plot_vram_usage(
    experiment_data: dict[str, dict[str, Any]], output_dir: Path
) -> Path:
    """
    Bar chart of peak VRAM usage.
    Includes horizontal line for GPU limit (4096 MB for RTX 3050).
    """
    labels = _experiment_labels(experiment_data)
    peaks: list[float] = []
    for info in experiment_data.values():
        vram_vals = [
            float(r["vram_peak_mb"])
            for r in info.get("results", [])
            if r.get("vram_peak_mb") is not None
        ]
        peaks.append(max(vram_vals) if vram_vals else 0.0)

    fig, ax = plt.subplots(figsize=_SINGLE_FIGSIZE)
    x = np.arange(len(labels))
    colors = [_COLORBLIND_PALETTE[i % len(_COLORBLIND_PALETTE)] for i in range(len(labels))]

    ax.bar(x, peaks, color=colors, edgecolor="black", linewidth=0.5)
    ax.axhline(y=4096, color="red", linestyle="--", linewidth=1.5, label="RTX 3050 Limit (4096 MB)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=_LABEL_SIZE - 1)
    ax.set_ylabel("Peak VRAM (MB)", fontsize=_LABEL_SIZE)
    ax.set_title("Peak VRAM Usage", fontsize=_TITLE_SIZE)
    ax.legend(fontsize=_LABEL_SIZE - 2)
    fig.tight_layout()
    return _save(fig, output_dir, "figure_vram_usage")


def plot_model_comparison(
    experiment_data: dict[str, dict[str, Any]], output_dir: Path
) -> Path:
    """
    Multi-panel figure (2×3) comparing all metrics across models.
    Panels: Success Rate, Recall, Tool Accuracy, Avg Steps, Latency, VRAM.
    """
    labels = _experiment_labels(experiment_data)
    n_exp = len(labels)

    # Gather per-panel data
    panel_defs: list[tuple[str, str, str, bool]] = [
        # (metric_key, y_label, title, from_summary)
        ("task_success_rate", "Rate", "Success Rate", True),
        ("memory_recall_accuracy", "Accuracy", "Memory Recall", True),
        ("tool_selection_accuracy", "Accuracy", "Tool Accuracy", True),
        ("avg_steps_per_task", "Steps", "Avg Steps/Task", True),
        ("latency_ms", "Latency (ms)", "Mean Latency", False),
        ("vram_peak_mb", "VRAM (MB)", "Peak VRAM", False),
    ]

    fig, axes = plt.subplots(2, 3, figsize=_COMPARISON_FIGSIZE)
    axes_flat = axes.flatten()

    for idx, (metric, ylabel, title, from_summary) in enumerate(panel_defs):
        ax = axes_flat[idx]
        if from_summary:
            vals: list[float] = []
            for info in experiment_data.values():
                v = info.get("summary", {}).get("metrics", {}).get(metric, 0.0)
                # Handle nested dict (latency has mean_ms)
                if isinstance(v, dict):
                    v = v.get("mean_ms", 0.0)
                vals.append(float(v))
            x = np.arange(n_exp)
            colors = [
                _COLORBLIND_PALETTE[i % len(_COLORBLIND_PALETTE)]
                for i in range(n_exp)
            ]
            ax.bar(x, vals, color=colors, edgecolor="black", linewidth=0.5)
        else:
            _, means, stds = _get_metric_per_experiment(experiment_data, metric)
            x = np.arange(n_exp)
            colors = [
                _COLORBLIND_PALETTE[i % len(_COLORBLIND_PALETTE)]
                for i in range(n_exp)
            ]
            ax.bar(x, means, yerr=stds, capsize=4, color=colors, edgecolor="black", linewidth=0.5)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=_LABEL_SIZE - 3, rotation=30, ha="right")
        ax.set_ylabel(ylabel, fontsize=_LABEL_SIZE - 2)
        ax.set_title(title, fontsize=_TITLE_SIZE - 2)

    fig.suptitle("Cross-Experiment Model Comparison", fontsize=_TITLE_SIZE, y=1.02)
    fig.tight_layout()
    return _save(fig, output_dir, "figure_model_comparison")


def generate_all_figures(
    experiment_data: dict[str, dict[str, Any]], output_dir: Path
) -> list[Path]:
    """Convenience function to generate all publication figures."""
    output = Path(output_dir)
    paths: list[Path] = []

    generators = [
        plot_latency_comparison,
        plot_memory_recall,
        plot_success_rate,
        plot_steps_per_task,
        plot_vram_usage,
        plot_model_comparison,
    ]

    for gen in generators:
        try:
            p = gen(experiment_data, output)
            paths.append(p)
        except Exception:
            logger.exception("Failed to generate figure: %s", gen.__name__)

    logger.info("Generated %d figures in %s", len(paths), output)
    return paths
