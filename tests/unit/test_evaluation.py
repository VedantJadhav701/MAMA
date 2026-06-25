"""
Unit tests for the MAMA Evaluation Layer.
"""
from __future__ import annotations

import pytest

from evaluation.latency import calculate_percentile, aggregate_latency_stats
from evaluation.memory_recall import evaluate_recall_accuracy, aggregate_recall_stats
from evaluation.task_success import evaluate_task_success, aggregate_success_stats
from evaluation.tool_accuracy import evaluate_tool_accuracy, aggregate_tool_stats


def test_calculate_percentile():
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert calculate_percentile(values, 50) == 30.0
    assert calculate_percentile(values, 90) == 50.0
    assert calculate_percentile([], 50) == 0.0


def test_evaluate_recall_accuracy():
    assert evaluate_recall_accuracy("Safe code is 8492.", ["8492"]) == 1.0
    assert evaluate_recall_accuracy("Safe code is 8492.", ["8492", "safe"]) == 1.0
    assert evaluate_recall_accuracy("Safe code is 8492.", ["8492", "unsafe"]) == 0.0
    assert evaluate_recall_accuracy("Safe code is 8492.", []) == 1.0


def test_aggregate_recall_stats():
    results = [
        {"task_type": "memory", "task_id": "t1", "final_answer": "Code 8492", "expected_answer_contains": ["8492"]},
        {"task_type": "memory", "task_id": "t2", "final_answer": "Wrong answer", "expected_answer_contains": ["8492"]},
        {"task_type": "reasoning", "task_id": "t3", "final_answer": "120", "expected_answer_contains": ["120"]},
    ]
    stats = aggregate_recall_stats(results)
    assert stats["total_memory_tasks"] == 2
    assert stats["recall_success_rate"] == 0.5
    assert stats["scores_by_id"]["t1"] == 1.0
    assert stats["scores_by_id"]["t2"] == 0.0


def test_aggregate_latency_stats():
    results = [
        {"latency_ms": 100.0, "memory_latency_ms": 5.0, "llm_latency_ms": 80.0},
        {"latency_ms": 200.0, "memory_latency_ms": 15.0, "llm_latency_ms": 160.0},
    ]
    stats = aggregate_latency_stats(results)
    assert stats["e2e"]["mean_ms"] == 150.0
    assert stats["e2e"]["p50_ms"] == 200.0  # max value due to 2 elements index selection logic
    assert stats["memory_retrieval"]["mean_ms"] == 10.0
    assert stats["llm_generation"]["mean_ms"] == 120.0


def test_evaluate_task_success():
    assert evaluate_task_success("Output 55.", ["55"]) is True
    assert evaluate_task_success("Output 55.", ["56"]) is False
    assert evaluate_task_success("Output.", []) is True


def test_aggregate_success_stats():
    results = [
        {"task_type": "reasoning", "final_answer": "120", "expected_answer_contains": ["120"], "steps": 2},
        {"task_type": "reasoning", "final_answer": "Wrong", "expected_answer_contains": ["120"], "steps": 4},
        {"task_type": "memory", "final_answer": "Correct", "expected_answer_contains": ["Correct"], "steps": 1},
    ]
    stats = aggregate_success_stats(results)
    assert stats["success_rate"] == 2.0 / 3.0
    assert stats["avg_steps"] == pytest.approx(7.0 / 3.0)
    assert stats["success_by_type"]["reasoning"] == 0.5
    assert stats["success_by_type"]["memory"] == 1.0


def test_evaluate_tool_accuracy():
    assert evaluate_tool_accuracy(["calculator"], ["calculator"]) == 1.0
    assert evaluate_tool_accuracy(["calculator", "wiki_lookup"], ["calculator"]) == 1.0
    assert evaluate_tool_accuracy(["wiki_lookup"], ["calculator"]) == 0.0
    assert evaluate_tool_accuracy([], ["calculator"]) == 0.0
    assert evaluate_tool_accuracy(["calculator"], []) == 0.0
    assert evaluate_tool_accuracy([], []) == 1.0


def test_aggregate_tool_stats():
    results = [
        {"expected_tools": ["calculator"], "tools_used": ["calculator"]},
        {"expected_tools": ["wiki_lookup"], "tools_used": []},
        {"expected_tools": [], "tools_used": []},
    ]
    stats = aggregate_tool_stats(results)
    assert stats["total_tasks_with_expected_tools"] == 2
    assert stats["mean_tool_accuracy"] == 0.5
