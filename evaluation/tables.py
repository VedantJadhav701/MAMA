"""
MAMA Evaluation Module — Table Generation

Produces publication-ready tables in Markdown and LaTeX for inclusion
in the research paper.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _safe_metric(
    info: dict[str, Any],
    summary_key: str,
    *,
    nested_key: str | None = None,
    from_results_key: str | None = None,
) -> float:
    """
    Extract a single numeric metric from experiment *info*.

    Tries ``info["summary"]["metrics"][summary_key]`` first; when
    *nested_key* is provided it drills one level deeper (e.g. for latency
    dicts with ``mean_ms``).  Falls back to computing from per-task results
    when *from_results_key* is given.
    """
    metrics = info.get("summary", {}).get("metrics", {})
    val = metrics.get(summary_key, None)

    if val is not None:
        if isinstance(val, dict) and nested_key:
            return float(val.get(nested_key, 0.0))
        if not isinstance(val, dict):
            return float(val)

    # Fallback: compute from per-task results
    if from_results_key:
        values = [
            float(r[from_results_key])
            for r in info.get("results", [])
            if r.get(from_results_key) is not None
        ]
        return float(np.mean(values)) if values else 0.0

    return 0.0


# ---------------------------------------------------------------------------
# Public table functions
# ---------------------------------------------------------------------------

def generate_overall_results_table(experiment_data: dict[str, dict[str, Any]]) -> str:
    """
    Table 1: Overall Results.

    Rows = experiments (model + memory config).
    Columns = Success Rate, Recall, Tool Acc, Avg Steps, Latency, VRAM.
    Returns markdown string.
    """
    headers = [
        "Experiment",
        "Success Rate",
        "Recall",
        "Tool Acc",
        "Avg Steps",
        "Latency (ms)",
        "VRAM (MB)",
    ]

    lines: list[str] = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for name, info in experiment_data.items():
        model = info.get("model", name)
        mem_label = info.get("memory_label", "")
        exp_label = f"{model} ({mem_label})" if mem_label else model

        success = _safe_metric(info, "task_success_rate") * 100
        recall = _safe_metric(info, "memory_recall_accuracy") * 100
        tool_acc = _safe_metric(info, "tool_selection_accuracy") * 100
        steps = _safe_metric(info, "avg_steps_per_task")
        latency = _safe_metric(
            info, "latency", nested_key="mean_ms", from_results_key="latency_ms"
        )
        vram = _safe_metric(info, "peak_vram_mb", from_results_key="vram_peak_mb")

        lines.append(
            f"| {exp_label} "
            f"| {success:.1f}% "
            f"| {recall:.1f}% "
            f"| {tool_acc:.1f}% "
            f"| {steps:.2f} "
            f"| {latency:.1f} "
            f"| {vram:.0f} |"
        )

    return "\n".join(lines)


def generate_ablation_table(
    experiment_data: dict[str, dict[str, Any]], model: str = "qwen2.5:3b"
) -> str:
    """
    Table 2: Ablation Study for a single model.

    Shows effect of adding each memory tier.
    Rows = memory configs A, B, C, D.
    Columns = all metrics with deltas from config A.
    Returns markdown string.
    """
    # Filter experiments matching the requested model
    filtered: list[tuple[str, dict]] = []
    for name, info in experiment_data.items():
        if info.get("model", "") == model:
            filtered.append((name, info))

    if not filtered:
        return f"_No experiments found for model `{model}`._"

    # Determine baseline (first matching experiment, assumed config A)
    baseline_name, baseline_info = filtered[0]

    def _metrics(info: dict) -> dict[str, float]:
        return {
            "Success Rate": _safe_metric(info, "task_success_rate") * 100,
            "Recall": _safe_metric(info, "memory_recall_accuracy") * 100,
            "Tool Acc": _safe_metric(info, "tool_selection_accuracy") * 100,
            "Avg Steps": _safe_metric(info, "avg_steps_per_task"),
            "Latency (ms)": _safe_metric(
                info, "latency", nested_key="mean_ms", from_results_key="latency_ms"
            ),
            "VRAM (MB)": _safe_metric(info, "peak_vram_mb", from_results_key="vram_peak_mb"),
        }

    baseline_metrics = _metrics(baseline_info)
    metric_names = list(baseline_metrics.keys())

    headers = ["Config"] + metric_names
    lines: list[str] = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for name, info in filtered:
        config_label = info.get("memory_config", name)
        m = _metrics(info)
        cells = [config_label]
        for key in metric_names:
            val = m[key]
            if name == baseline_name:
                cells.append(f"{val:.2f}")
            else:
                delta = val - baseline_metrics[key]
                sign = "+" if delta >= 0 else ""
                cells.append(f"{val:.2f} ({sign}{delta:.2f})")
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


def generate_hardware_table(hardware_profile: dict[str, Any]) -> str:
    """
    Table 3: Hardware Profile.

    Formatted table of system specs.
    Returns markdown string.
    """
    if not hardware_profile:
        return "_No hardware profile provided._"

    lines: list[str] = [
        "| Component | Specification |",
        "| --- | --- |",
    ]

    for key, value in hardware_profile.items():
        # Pretty-print the key
        label = key.replace("_", " ").title()
        lines.append(f"| {label} | {value} |")

    return "\n".join(lines)


def generate_latex_table(markdown_table: str) -> str:
    """Convert a markdown table string to LaTeX tabular format."""
    if not markdown_table.strip():
        return ""

    raw_lines = [
        line.strip() for line in markdown_table.strip().splitlines() if line.strip()
    ]

    # Parse header
    header_parts = [c.strip() for c in raw_lines[0].split("|") if c.strip()]
    n_cols = len(header_parts)

    col_spec = "l" + "r" * (n_cols - 1)
    tex_lines: list[str] = [
        r"\begin{tabular}{" + col_spec + "}",
        r"\toprule",
        " & ".join(header_parts) + r" \\",
        r"\midrule",
    ]

    # Skip separator line (index 1) and process data rows
    for line in raw_lines[2:]:
        parts = [c.strip() for c in line.split("|") if c.strip()]
        # Escape special LaTeX chars in cell values
        escaped = [
            p.replace("%", r"\%").replace("_", r"\_") for p in parts
        ]
        tex_lines.append(" & ".join(escaped) + r" \\")

    tex_lines.append(r"\bottomrule")
    tex_lines.append(r"\end{tabular}")
    return "\n".join(tex_lines)


def save_tables(
    experiment_data: dict[str, dict[str, Any]],
    output_dir: Path,
    hardware_profile: dict[str, Any] | None = None,
) -> list[Path]:
    """Generate and save all tables as .md and .tex files."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # Table 1 — Overall Results
    md1 = generate_overall_results_table(experiment_data)
    _write_pair(output, "table_overall_results", md1, saved)

    # Table 2 — Ablation (for each unique model)
    models_seen: set[str] = set()
    for info in experiment_data.values():
        m = info.get("model", "")
        if m and m not in models_seen:
            models_seen.add(m)
            md2 = generate_ablation_table(experiment_data, model=m)
            safe_name = m.replace(":", "_").replace(".", "_")
            _write_pair(output, f"table_ablation_{safe_name}", md2, saved)

    # Table 3 — Hardware
    if hardware_profile:
        md3 = generate_hardware_table(hardware_profile)
        _write_pair(output, "table_hardware", md3, saved)

    logger.info("Saved %d table files in %s", len(saved), output)
    return saved


def _write_pair(
    output_dir: Path, stem: str, markdown: str, saved: list[Path]
) -> None:
    """Write a markdown table and its LaTeX conversion side-by-side."""
    md_path = output_dir / f"{stem}.md"
    tex_path = output_dir / f"{stem}.tex"

    md_path.write_text(markdown, encoding="utf-8")
    saved.append(md_path)

    tex = generate_latex_table(markdown)
    tex_path.write_text(tex, encoding="utf-8")
    saved.append(tex_path)
