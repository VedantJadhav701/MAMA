"""
MAMA Evaluation Module — Statistical Analysis

Computes descriptive statistics, confidence intervals, per-experiment
summaries (overall and by task_type), cross-experiment comparisons,
and formatted summary tables for inclusion in the paper.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy import stats as scipy_stats

logger = logging.getLogger(__name__)


def compute_descriptive_stats(values: list[float]) -> dict:
    """Returns mean, median, std, min, max, p50, p95, p99, count."""
    if not values:
        return {
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "count": 0,
        }

    arr = np.array(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "count": len(arr),
    }


def compute_confidence_interval(
    values: list[float], confidence: float = 0.95
) -> tuple[float, float]:
    """Returns (lower, upper) bounds using scipy.stats.t distribution."""
    if len(values) < 2:
        val = values[0] if values else 0.0
        return (val, val)

    arr = np.array(values, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    se = float(scipy_stats.sem(arr))
    t_crit = float(scipy_stats.t.ppf((1 + confidence) / 2, df=n - 1))
    margin = t_crit * se
    return (mean - margin, mean + margin)


def compute_experiment_statistics(results: list[dict]) -> dict:
    """
    Takes a list of per-task result dicts (from results.json format) and
    computes full statistical summaries for all metrics: success_rate,
    recall, tool_accuracy, steps, latency_ms, memory_latency_ms, tokens,
    llm_calls, vram_peak_mb.  Groups by task_type as well.
    """
    if not results:
        return {}

    # --- Helper to extract values safely ---
    def _extract(key: str) -> list[float]:
        return [float(r[key]) for r in results if r.get(key) is not None]

    # --- Overall metrics ---
    successes = [float(r.get("success", False)) for r in results]
    recall_vals = [
        r["recall_accuracy"]
        for r in results
        if r.get("task_type") == "memory" and r.get("recall_accuracy") is not None
    ]
    tool_acc_vals = [
        r["tool_accuracy"]
        for r in results
        if r.get("expected_tools") and r.get("tool_accuracy") is not None
    ]

    overall: dict[str, Any] = {
        "success_rate": compute_descriptive_stats(successes),
        "recall": compute_descriptive_stats(recall_vals),
        "tool_accuracy": compute_descriptive_stats(tool_acc_vals),
        "steps": compute_descriptive_stats(_extract("steps")),
        "latency_ms": compute_descriptive_stats(_extract("latency_ms")),
        "memory_latency_ms": compute_descriptive_stats(_extract("memory_latency_ms")),
        "tokens": compute_descriptive_stats(_extract("tokens")),
        "llm_calls": compute_descriptive_stats(_extract("llm_calls")),
        "vram_peak_mb": compute_descriptive_stats(_extract("vram_peak_mb")),
    }

    # Add confidence intervals for key metrics
    for key in ("latency_ms", "steps", "tokens"):
        vals = _extract(key)
        overall[f"{key}_ci"] = compute_confidence_interval(vals)

    # --- Grouped by task_type ---
    task_types: dict[str, list[dict]] = {}
    for r in results:
        tt = r.get("task_type", "unknown")
        task_types.setdefault(tt, []).append(r)

    by_type: dict[str, dict] = {}
    for tt, tt_results in task_types.items():
        tt_successes = [float(r.get("success", False)) for r in tt_results]
        tt_steps = [float(r["steps"]) for r in tt_results if r.get("steps") is not None]
        tt_latency = [
            float(r["latency_ms"]) for r in tt_results if r.get("latency_ms") is not None
        ]
        by_type[tt] = {
            "count": len(tt_results),
            "success_rate": compute_descriptive_stats(tt_successes),
            "steps": compute_descriptive_stats(tt_steps),
            "latency_ms": compute_descriptive_stats(tt_latency),
        }

    return {"overall": overall, "by_type": by_type}


def compare_experiments(experiment_stats: dict[str, dict]) -> dict:
    """
    Takes a dict of {experiment_name: statistics} (each value is the output
    of ``compute_experiment_statistics``) and produces comparison tables.
    Computes deltas and percentage improvements relative to the first baseline.
    """
    if not experiment_stats:
        return {}

    names = list(experiment_stats.keys())
    baseline_name = names[0]
    baseline = experiment_stats[baseline_name].get("overall", {})

    comparison_metrics = [
        "success_rate",
        "steps",
        "latency_ms",
        "tokens",
        "vram_peak_mb",
    ]

    rows: dict[str, dict[str, Any]] = {}
    for name, exp_stats in experiment_stats.items():
        overall = exp_stats.get("overall", {})
        row: dict[str, Any] = {"experiment": name}
        for metric in comparison_metrics:
            val = overall.get(metric, {}).get("mean", 0.0)
            row[metric] = val
            if name != baseline_name:
                bl_val = baseline.get(metric, {}).get("mean", 0.0)
                row[f"{metric}_delta"] = val - bl_val
                if bl_val != 0.0:
                    row[f"{metric}_pct_change"] = ((val - bl_val) / abs(bl_val)) * 100
                else:
                    row[f"{metric}_pct_change"] = 0.0
        rows[name] = row

    return {"baseline": baseline_name, "experiments": rows}


def format_stats_table(stats: dict, format: str = "markdown") -> str:
    """Formats statistics as markdown or latex table string."""
    if not stats:
        return ""

    experiments = stats.get("experiments", {})
    if not experiments:
        return ""

    metrics = ["success_rate", "steps", "latency_ms", "tokens", "vram_peak_mb"]
    headers = ["Experiment", "Success Rate", "Avg Steps", "Latency (ms)", "Tokens", "VRAM (MB)"]

    if format == "latex":
        return _format_latex(experiments, metrics, headers)
    return _format_markdown(experiments, metrics, headers)


def _format_markdown(
    experiments: dict[str, dict], metrics: list[str], headers: list[str]
) -> str:
    """Build a markdown-formatted table."""
    lines: list[str] = []
    # Header
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for name, row in experiments.items():
        cells = [name]
        for m in metrics:
            val = row.get(m, 0.0)
            delta_key = f"{m}_pct_change"
            if delta_key in row:
                pct = row[delta_key]
                sign = "+" if pct >= 0 else ""
                cells.append(f"{val:.2f} ({sign}{pct:.1f}%)")
            else:
                cells.append(f"{val:.2f}")
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


def _format_latex(
    experiments: dict[str, dict], metrics: list[str], headers: list[str]
) -> str:
    """Build a LaTeX tabular-formatted table."""
    col_spec = "l" + "r" * len(metrics)
    lines: list[str] = [
        r"\begin{tabular}{" + col_spec + "}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]

    for name, row in experiments.items():
        cells = [name.replace("_", r"\_")]
        for m in metrics:
            val = row.get(m, 0.0)
            delta_key = f"{m}_pct_change"
            if delta_key in row:
                pct = row[delta_key]
                sign = "+" if pct >= 0 else ""
                cells.append(f"{val:.2f} ({sign}{pct:.1f}\\%)")
            else:
                cells.append(f"{val:.2f}")
        lines.append(" & ".join(cells) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)
