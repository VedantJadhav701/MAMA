"""
MAMA Evaluation Module — Latency & System Performance

Analyzes execution times, network/Ollama delays, memory retrieval overhead,
and computes percentiles (p50, p95, p99) for paper tables.
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def calculate_percentile(values: list[float], percentile: float) -> float:
    """Calculate the percentile of a list of numeric values."""
    if not values:
        return 0.0
    sorted_val = sorted(values)
    idx = min(int(len(sorted_val) * percentile / 100.0), len(sorted_val) - 1)
    return sorted_val[idx]


def aggregate_latency_stats(results: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Computes aggregate latency statistics across all task results.
    """
    e2e_latencies = [
        r["latency_ms"] for r in results if r.get("latency_ms") is not None
    ]
    memory_latencies = [
        r["memory_latency_ms"]
        for r in results
        if r.get("memory_latency_ms") is not None
    ]
    llm_latencies = [
        r["llm_latency_ms"] for r in results if r.get("llm_latency_ms") is not None
    ]

    return {
        "e2e": {
            "mean_ms": sum(e2e_latencies) / len(e2e_latencies) if e2e_latencies else 0.0,
            "min_ms": min(e2e_latencies) if e2e_latencies else 0.0,
            "max_ms": max(e2e_latencies) if e2e_latencies else 0.0,
            "p50_ms": calculate_percentile(e2e_latencies, 50),
            "p95_ms": calculate_percentile(e2e_latencies, 95),
            "p99_ms": calculate_percentile(e2e_latencies, 99),
        },
        "memory_retrieval": {
            "mean_ms": (
                sum(memory_latencies) / len(memory_latencies)
                if memory_latencies
                else 0.0
            ),
            "p50_ms": calculate_percentile(memory_latencies, 50),
            "p95_ms": calculate_percentile(memory_latencies, 95),
        },
        "llm_generation": {
            "mean_ms": sum(llm_latencies) / len(llm_latencies) if llm_latencies else 0.0,
            "p50_ms": calculate_percentile(llm_latencies, 50),
            "p95_ms": calculate_percentile(llm_latencies, 95),
        },
    }
