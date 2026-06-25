"""
MAMA Evaluation Module — Task Success Rate

Compares final answer outputs to expected outputs and calculates task completion
success rates and average steps per task.
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def evaluate_task_success(final_answer: str, expected_contains: list[str]) -> bool:
    """
    Determine if the task succeeded based on substring matching.
    """
    if not expected_contains:
        return True

    final_answer_clean = final_answer.strip().lower()
    for term in expected_contains:
        term_clean = term.strip().lower()
        if term_clean not in final_answer_clean:
            return False

    return True


def aggregate_success_stats(results: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Compute aggregate success rates and planning steps.
    """
    if not results:
        return {"success_rate": 0.0, "total_tasks": 0, "avg_steps": 0.0}

    total_tasks = len(results)
    successful_tasks = 0
    total_steps = 0

    success_by_type: dict[str, dict[str, int]] = {}

    for r in results:
        task_type = r.get("task_type", "unknown")
        if task_type not in success_by_type:
            success_by_type[task_type] = {"success": 0, "total": 0}

        ans = r.get("final_answer", "")
        expected = r.get("expected_answer_contains", [])
        success = evaluate_task_success(ans, expected)

        success_by_type[task_type]["total"] += 1
        if success:
            success_by_type[task_type]["success"] += 1
            successful_tasks += 1

        total_steps += r.get("steps", 0)

    rates_by_type = {
        k: v["success"] / v["total"] if v["total"] else 0.0
        for k, v in success_by_type.items()
    }

    return {
        "success_rate": successful_tasks / total_tasks,
        "total_tasks": total_tasks,
        "avg_steps": total_steps / total_tasks,
        "success_by_type": rates_by_type,
    }
