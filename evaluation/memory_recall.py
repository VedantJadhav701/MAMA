"""
MAMA Evaluation Module — Memory Recall Accuracy

Evaluates the agent's ability to recall stored facts across different distraction scales
(e.g., recall_10, recall_50, recall_100).
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def evaluate_recall_accuracy(final_answer: str, expected_contains: list[str]) -> float:
    """
    Calculate the recall accuracy score (0.0 or 1.0) for a single memory task.

    Checks if all expected target strings are present in the final answer (case-insensitive).
    """
    if not expected_contains:
        return 1.0

    final_answer_clean = final_answer.strip().lower()
    for term in expected_contains:
        term_clean = term.strip().lower()
        if term_clean not in final_answer_clean:
            logger.debug(
                "Recall failed: expected term '%s' not found in answer: '%s'",
                term_clean,
                final_answer,
            )
            return 0.0

    return 1.0


def aggregate_recall_stats(results: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Compute aggregate recall statistics across a list of memory task runs.
    """
    memory_tasks = [r for r in results if r.get("task_type") == "memory"]
    if not memory_tasks:
        return {"recall_success_rate": 0.0, "total_memory_tasks": 0}

    successful = 0
    scores_by_id = {}
    for task in memory_tasks:
        ans = task.get("final_answer", "")
        expected = task.get("expected_answer_contains", [])
        score = evaluate_recall_accuracy(ans, expected)
        if score == 1.0:
            successful += 1
        scores_by_id[task["task_id"]] = score

    return {
        "recall_success_rate": successful / len(memory_tasks),
        "total_memory_tasks": len(memory_tasks),
        "scores_by_id": scores_by_id,
    }
