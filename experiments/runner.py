"""
MAMA Automated Experiment & Benchmark Runner

Executes the three benchmark baselines (ReAct only, ReAct + Memory, MAMA v1)
across Memory, Reasoning, Planning, and Tool Use datasets.
Generates comprehensive results in JSON and CSV formats with statistical summaries.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import time
from pathlib import Path
from typing import Any

from evaluation.latency import calculate_percentile
from evaluation.memory_recall import evaluate_recall_accuracy
from evaluation.task_success import evaluate_task_success
from evaluation.tool_accuracy import evaluate_tool_accuracy
from mama.config.settings import MAMASettings, get_settings
from mama.graph.workflow import build_workflow
from mama.memory.manager import MemoryManager
from mama.reasoning.ollama_provider import OllamaProvider
from mama.schemas import MemoryEntry, MemoryType, Role
from mama.tools.builtin import CalculatorTool, FileTool, WikiLookupTool
from mama.tools.base import ToolRegistry
from mama.utils.logging import setup_logging
from mama.utils.vram import get_vram_usage_mb

# Set up logging for experiments
logger = logging.getLogger("mama.experiments")


class DisabledMemoryManager(MemoryManager):
    """Bypasses memory storage and retrieval for the 'ReAct only' baseline."""

    async def retrieve(self, query: str, top_k: int = 5) -> list[Any]:
        return []

    async def store_interaction(
        self, role: Role, content: str, metadata: dict[str, Any] | None = None
    ) -> None:
        pass

    async def encode(
        self, content: str, metadata: dict[str, Any] | None = None
    ) -> MemoryEntry:
        return MemoryEntry(
            content=content,
            embedding=[0.0] * self._settings.embedding_dimension,
            memory_type=MemoryType.EPISODIC,
        )


class MockEmbeddingModel:
    """Fast deterministic embedder to avoid loading sentence-transformers during benchmarking."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def embed(self, text: str) -> list[float]:
        # Simple deterministic vector mapping based on text content
        vec = [0.0] * self.dimension
        if not text:
            return vec
        # Hash-based index setting to create distinct vectors
        val = sum(ord(c) for c in text)
        idx1 = val % self.dimension
        idx2 = (val * 7) % self.dimension
        vec[idx1] = 1.0
        vec[idx2] = 0.5
        return vec


async def run_task(
    workflow: Any,
    memory_manager: MemoryManager,
    task: dict[str, Any],
    task_type: str,
    baseline: str,
) -> dict[str, Any]:
    """Execute a single benchmark task and record metrics."""
    # 1. Clear memory from previous runs to ensure full task isolation
    memory_manager.working.clear()
    await memory_manager.episodic.clear()
    await memory_manager.semantic.clear()

    # 2. Get baseline VRAM
    vram_start = get_vram_usage_mb()

    # 3. Setup facts for memory tasks
    setup_facts = task.get("setup_facts", [])
    for fact in setup_facts:
        if baseline == "mama_v1":
            # For MAMA v1, pre-consolidate facts into semantic memory by simulating accesses
            entry = await memory_manager.encode(fact)
            # Simulate 3 accesses to promote to semantic tier
            entry.access_count = 3
            await memory_manager.consolidate()
        elif baseline == "react_memory":
            # Store in standard episodic memory
            await memory_manager.store_interaction(Role.ASSISTANT, fact)
        # baseline_react does nothing (memory disabled)

    # 4. Invoke Agent Workflow
    query = task["query"]
    start_time = time.perf_counter()

    # Measure memory retrieval overhead during invocation
    mem_start = time.perf_counter()
    mem_context = await memory_manager.retrieve(query, top_k=5)
    memory_latency_ms = (time.perf_counter() - mem_start) * 1000

    result = await workflow.ainvoke(
        {
            "query": query,
            "messages": [],
            "react_steps": [],
            "tool_results": [],
            "current_step": 0,
            "should_continue": True,
            "total_llm_calls": 0,
            "total_tokens": 0,
            "metadata": {},
        }
    )

    elapsed_ms = (time.perf_counter() - start_time) * 1000
    vram_end = get_vram_usage_mb()

    # Calculate metrics
    final_answer = result.get("final_answer", "")
    expected_contains = task.get("expected_answer_contains", [])
    expected_tools = task.get("expected_tools", [])

    # Evaluate accuracies
    success = evaluate_task_success(final_answer, expected_contains)
    recall_acc = (
        evaluate_recall_accuracy(final_answer, expected_contains)
        if task_type == "memory"
        else 1.0
    )

    tools_called = [r.tool_name for r in result.get("tool_results", [])]
    tool_acc = evaluate_tool_accuracy(tools_called, expected_tools)

    # Extract LLM Latency
    llm_latency_ms = sum(
        tr.execution_time_ms for tr in result.get("tool_results", [])
    )  # approximate

    return {
        "task_id": task["id"],
        "task_type": task_type,
        "query": query,
        "final_answer": final_answer,
        "success": success,
        "recall_accuracy": recall_acc,
        "tool_accuracy": tool_acc,
        "steps": result.get("current_step", 0),
        "latency_ms": elapsed_ms,
        "memory_latency_ms": memory_latency_ms,
        "llm_latency_ms": llm_latency_ms,
        "tokens": result.get("total_tokens", 0),
        "llm_calls": result.get("total_llm_calls", 0),
        "vram_start_mb": vram_start,
        "vram_end_mb": vram_end,
        "vram_peak_mb": max(vram_start, vram_end),
        "tools_used": tools_called,
        "expected_tools": expected_tools,
        "expected_answer_contains": expected_contains,
    }


async def run_baseline_experiment(
    baseline: str, datasets: list[str], settings: MAMASettings
) -> list[dict[str, Any]]:
    """Runs the full benchmark suite for a specific baseline configuration."""
    logger.info("Initializing baseline experiment: %s", baseline)

    # Load deterministic embedder
    embedder = MockEmbeddingModel(dimension=settings.embedding_dimension)

    # Instantiate LLM Provider
    llm = OllamaProvider(settings)
    if not await llm.health_check():
        logger.warning(
            "Ollama server not running or model %s not pulled. Benchmarking will fail or fallback.",
            settings.ollama_model,
        )

    # Configure Memory Manager based on baseline
    if baseline == "baseline_react":
        memory_manager = DisabledMemoryManager(settings, embedder.embed)
    else:
        memory_manager = MemoryManager(settings, embedder.embed)

    # Register tools
    tools = ToolRegistry()
    tools.register(CalculatorTool())
    tools.register(WikiLookupTool())
    tools.register(FileTool())

    # Build LangGraph workflow
    workflow = build_workflow(
        memory=memory_manager,
        llm=llm,
        tools=tools,
        max_steps=settings.max_react_steps,
    )

    results = []
    benchmarks_dir = Path("./benchmarks")

    for ds in datasets:
        task_file = benchmarks_dir / ds / "tasks.json"
        if not task_file.exists():
            logger.warning("Task file %s not found. Skipping.", task_file)
            continue

        with open(task_file, encoding="utf-8") as f:
            tasks = json.load(f)

        logger.info("Running %d tasks from dataset: %s", len(tasks), ds)
        for task in tasks:
            logger.info("Running task %s: %s", task["id"], task["query"][:60])
            try:
                res = await run_task(
                    workflow, memory_manager, task, task_type=ds, baseline=baseline
                )
                results.append(res)
                logger.info(
                    "Task %s complete | success=%s | latency=%.1fms | steps=%d",
                    task["id"],
                    res["success"],
                    res["latency_ms"],
                    res["steps"],
                )
            except Exception as e:
                logger.error("Failed to run task %s: %s", task["id"], e, exc_info=True)

    return results


def save_results(baseline: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    """Saves results to JSON and CSV and returns statistical summaries."""
    output_dir = Path(f"./experiments/{baseline}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save JSON
    with open(output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # 2. Save CSV
    headers = [
        "task_id",
        "task_type",
        "success",
        "recall_accuracy",
        "tool_accuracy",
        "steps",
        "latency_ms",
        "memory_latency_ms",
        "tokens",
        "llm_calls",
        "vram_peak_mb",
    ]
    with open(output_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    # 3. Compute Summary Statistics
    total_tasks = len(results)
    if total_tasks == 0:
        return {}

    successes = [r["success"] for r in results]
    recall_accs = [r["recall_accuracy"] for r in results if r["task_type"] == "memory"]
    tool_accs = [r["tool_accuracy"] for r in results if r["expected_tools"]]
    steps = [r["steps"] for r in results]
    latencies = [r["latency_ms"] for r in results]
    mem_latencies = [r["memory_latency_ms"] for r in results]
    tokens = [r["tokens"] for r in results]
    peaks_vram = [r["vram_peak_mb"] for r in results]

    summary = {
        "baseline": baseline,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "metrics": {
            "task_success_rate": sum(successes) / total_tasks,
            "memory_recall_accuracy": sum(recall_accs) / len(recall_accs) if recall_accs else 1.0,
            "tool_selection_accuracy": sum(tool_accs) / len(tool_accs) if tool_accs else 1.0,
            "avg_steps_per_task": sum(steps) / total_tasks,
            "latency": {
                "mean_ms": sum(latencies) / total_tasks,
                "p50_ms": calculate_percentile(latencies, 50),
                "p95_ms": calculate_percentile(latencies, 95),
            },
            "memory_retrieval_latency": {
                "mean_ms": sum(mem_latencies) / total_tasks,
                "p50_ms": calculate_percentile(mem_latencies, 50),
            },
            "avg_tokens_per_task": sum(tokens) / total_tasks,
            "peak_vram_mb": max(peaks_vram) if peaks_vram else 0.0,
        },
    }

    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def setup_experiment_logging(baseline: str) -> None:
    """Setup custom file logger for the active experiment."""
    output_dir = Path(f"./experiments/{baseline}")
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / "experiment.log"

    # Reset any existing file handlers for this logger
    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh.setFormatter(formatter)
    logger.addHandler(fh)


async def main() -> None:
    parser = argparse.ArgumentParser(description="MAMA Research Validation Runner")
    parser.add_argument(
        "--baseline",
        choices=["baseline_react", "react_memory", "mama_v1", "all"],
        default="all",
        help="The benchmark baseline configuration to run.",
    )
    parser.add_argument(
        "--dataset",
        choices=["memory", "reasoning", "planning", "tool_use", "all"],
        default="all",
        help="Specific task dataset to evaluate.",
    )
    args = parser.parse_args()

    setup_logging(level="INFO", log_format="console")
    settings = get_settings()

    baselines = (
        ["baseline_react", "react_memory", "mama_v1"]
        if args.baseline == "all"
        else [args.baseline]
    )
    datasets = (
        ["memory", "reasoning", "planning", "tool_use"]
        if args.dataset == "all"
        else [args.dataset]
    )

    comparison_summary = {}

    for bl in baselines:
        setup_experiment_logging(bl)
        logger.info("=========================================")
        logger.info("STARTING EXPERIMENT: %s", bl)
        logger.info("=========================================")

        results = await run_baseline_experiment(bl, datasets, settings)
        summary = save_results(bl, results)

        comparison_summary[bl] = summary.get("metrics", {})
        logger.info("COMPLETED EXPERIMENT: %s", bl)
        logger.info("Success Rate: %.2f", comparison_summary[bl].get("task_success_rate", 0.0))
        logger.info("Average Steps: %.2f", comparison_summary[bl].get("avg_steps_per_task", 0.0))
        logger.info("Mean Latency: %.1f ms", comparison_summary[bl].get("latency", {}).get("mean_ms", 0.0))

    # Print Final Comparison Matrix
    print("\n" + "=" * 80)
    print("  MAMA RESEARCH VALIDATION COMPARISON MATRIX")
    print("=" * 80)
    print(
        f"{'Baseline':<18} | {'Success %':<9} | {'Recall %':<9} | {'Tool Acc %':<10} | {'Avg Steps':<9} | {'Latency (mean)':<14} | {'VRAM Peak'}"
    )
    print("-" * 80)
    for bl, metrics in comparison_summary.items():
        if not metrics:
            continue
        lat = metrics.get("latency", {}).get("mean_ms", 0.0)
        print(
            f"{bl:<18} | "
            f"{metrics.get('task_success_rate', 0.0)*100:>8.1f}% | "
            f"{metrics.get('memory_recall_accuracy', 0.0)*100:>8.1f}% | "
            f"{metrics.get('tool_selection_accuracy', 0.0)*100:>9.1f}% | "
            f"{metrics.get('avg_steps_per_task', 0.0):>9.2f} | "
            f"{lat:>10.1f} ms | "
            f"{metrics.get('peak_vram_mb', 0.0):>10.1f} MB"
        )
    print("=" * 80 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
