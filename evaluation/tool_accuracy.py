"""
MAMA Evaluation Module — Tool Selection Accuracy

Calculates tool call accuracy by comparing agent-selected tools
with ground-truth expected tools.
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def evaluate_tool_accuracy(tools_called: list[str], expected_tools: list[str]) -> float:
    """
    Evaluate tool selection accuracy for a single task.

    Returns the proportion of expected tools that were correctly invoked.
    If no tools are expected, returns 1.0 if no tools were called, else 0.0.
    """
    if not expected_tools:
        return 1.0 if not tools_called else 0.0

    matched = 0
    for t in expected_tools:
        if t in tools_called:
            matched += 1

    return matched / len(expected_tools)


def aggregate_tool_stats(results: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Compute aggregate tool selection accuracy metrics.
    """
    tasks_with_expected_tools = [
        r for r in results if r.get("expected_tools")
    ]
    
    if not tasks_with_expected_tools:
        # If no tasks expect tools, check if tools were called unnecessarily
        all_called_count = sum(len(r.get("tools_used", [])) for r in results)
        return {
            "mean_tool_accuracy": 1.0 if all_called_count == 0 else 0.0,
            "total_tasks_with_expected_tools": 0,
            "total_unnecessary_tool_calls": all_called_count,
        }

    total_accuracy = 0.0
    for r in tasks_with_expected_tools:
        called = r.get("tools_used", [])
        expected = r.get("expected_tools", [])
        total_accuracy += evaluate_tool_accuracy(called, expected)

    return {
        "mean_tool_accuracy": total_accuracy / len(tasks_with_expected_tools),
        "total_tasks_with_expected_tools": len(tasks_with_expected_tools),
    }
