"""
MAMA Automated Experiment Matrix Runner

Executes all 16 combinations (4 models x 4 memory configurations)
across Memory, Reasoning, Planning, and Tool Use datasets.
Generates results in JSON and CSV formats with CPU/GPU metrics.
"""
from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import asyncio
import csv
import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

from evaluation.latency import calculate_percentile
from evaluation.memory_recall import evaluate_recall_accuracy
from evaluation.task_success import evaluate_task_success
from evaluation.tool_accuracy import evaluate_tool_accuracy
from mama.config.settings import MAMASettings, get_settings
from mama.graph.workflow import build_workflow
from mama.memory.embeddings import SentenceTransformerEmbedder
from mama.memory.manager import (
    MemoryManager,
    WorkingEpisodicMemoryManager,
    WorkingOnlyMemoryManager,
)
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


def set_seeds(seed: int = 42) -> None:
    """Pin all random seeds for deterministic execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


async def run_task(
    workflow: Any,
    memory_manager: MemoryManager,
    task: dict[str, Any],
    task_type: str,
    config_id: str,
) -> dict[str, Any]:
    """Execute a single benchmark task and record metrics."""
    # 1. Clear memory from previous runs to ensure full task isolation
    memory_manager.working.clear()
    await memory_manager.episodic.clear()
    await memory_manager.semantic.clear()

    # 2. Get baseline RAM/VRAM
    vram_start = get_vram_usage_mb()
    process = psutil.Process()
    ram_start = process.memory_info().rss / (1024 * 1024)

    # 3. Setup facts for memory tasks
    setup_facts = task.get("setup_facts", [])
    for fact in setup_facts:
        if config_id == "D":
            # For Full MAMA, pre-consolidate facts into semantic memory
            entry = await memory_manager.encode(fact)
            entry.access_count = 3
            await memory_manager.consolidate()
        elif config_id in ("B", "C"):
            # Store in working (B) or working+episodic (C)
            await memory_manager.store_interaction(Role.ASSISTANT, fact)
        # Config A does nothing (memory disabled)

    # 4. Invoke Agent Workflow
    query = task["query"]
    start_time = time.perf_counter()

    # Measure memory retrieval latency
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
    ram_end = process.memory_info().rss / (1024 * 1024)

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
    )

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
        "cpu_ram_start_mb": ram_start,
        "cpu_ram_end_mb": ram_end,
        "peak_cpu_ram_mb": max(ram_start, ram_end),
        "tools_used": tools_called,
        "expected_tools": expected_tools,
        "expected_answer_contains": expected_contains,
    }


def save_results(
    experiment_id: str,
    results: list[dict[str, Any]],
    model_name: str,
    config_label: str,
) -> dict[str, Any]:
    """Saves results to JSON and CSV and returns summary statistics."""
    output_dir = Path(f"./experiments/matrix/{experiment_id}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save JSON results
    with open(output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # 2. Save CSV results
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
        "peak_cpu_ram_mb",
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
    llm_calls = [r["llm_calls"] for r in results]
    peaks_vram = [r["vram_peak_mb"] for r in results]
    peaks_cpu = [r["peak_cpu_ram_mb"] for r in results]

    summary = {
        "experiment_id": experiment_id,
        "model": model_name,
        "memory_config": experiment_id.split("_")[-1],
        "memory_label": config_label,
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
            "avg_llm_calls": sum(llm_calls) / total_tasks,
            "peak_vram_mb": max(peaks_vram) if peaks_vram else 0.0,
            "peak_cpu_ram_mb": max(peaks_cpu) if peaks_cpu else 0.0,
        },
    }

    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def setup_experiment_logging(experiment_id: str) -> None:
    """Setup custom file logger for the active experiment."""
    output_dir = Path(f"./experiments/matrix/{experiment_id}")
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


async def run_experiment(
    model_name: str,
    config_id: str,
    config_info: dict[str, Any],
    datasets: list[str],
    embedder: SentenceTransformerEmbedder,
    settings: MAMASettings,
) -> dict[str, Any]:
    """Runs a single experiment configuration."""
    # 1. Format Experiment ID
    safe_model = model_name.replace(":", "").replace(".", "")
    experiment_id = f"exp_{safe_model}_{config_id}"

    setup_experiment_logging(experiment_id)
    logger.info("=========================================")
    logger.info("STARTING EXPERIMENT: %s", experiment_id)
    logger.info("Model: %s | Config: %s (%s)", model_name, config_id, config_info["label"])
    logger.info("=========================================")

    # Update settings for this run
    run_settings = get_settings(
        ollama_model=model_name,
        random_seed=42,
        experiment_id=experiment_id,
    )

    # 2. Instantiate LLM Provider
    llm = OllamaProvider(run_settings)
    if not await llm.health_check():
        logger.warning("Ollama model %s not available. Run may fail.", model_name)

    # 3. Create appropriate memory manager
    manager_class = config_info["manager_class"]
    if manager_class == "DisabledMemoryManager":
        memory_manager = DisabledMemoryManager(run_settings, embedder.embed)
    elif manager_class == "WorkingOnlyMemoryManager":
        memory_manager = WorkingOnlyMemoryManager(run_settings, embedder.embed)
    elif manager_class == "WorkingEpisodicMemoryManager":
        memory_manager = WorkingEpisodicMemoryManager(run_settings, embedder.embed)
    else:
        memory_manager = MemoryManager(run_settings, embedder.embed)

    # 4. Register tools
    tools = ToolRegistry()
    tools.register(CalculatorTool())
    tools.register(WikiLookupTool())
    tools.register(FileTool())

    # 5. Build LangGraph workflow
    workflow = build_workflow(
        memory=memory_manager,
        llm=llm,
        tools=tools,
        max_steps=run_settings.max_react_steps,
    )

    # 6. Run tasks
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
            # Re-seed before each task to ensure complete determinism
            set_seeds(42)
            logger.info("Running task %s: %s", task["id"], task["query"][:60])
            try:
                res = await run_task(
                    workflow, memory_manager, task, task_type=ds, config_id=config_id
                )
                results.append(res)
                logger.info(
                    "Task %s complete | success=%s | latency=%.1fms | steps=%d | CPU RAM=%.1fMB",
                    task["id"],
                    res["success"],
                    res["latency_ms"],
                    res["steps"],
                    res["peak_cpu_ram_mb"],
                )
            except Exception as e:
                logger.error("Failed to run task %s: %s", task["id"], e, exc_info=True)

    # 7. Save results and return summary
    summary = save_results(experiment_id, results, model_name, config_info["label"])
    logger.info("COMPLETED EXPERIMENT: %s", experiment_id)
    if summary and "metrics" in summary:
        logger.info("Success Rate: %.2f", summary["metrics"]["task_success_rate"])
        logger.info("Average Steps: %.2f", summary["metrics"]["avg_steps_per_task"])
        logger.info("Mean Latency: %.1f ms", summary["metrics"]["latency"]["mean_ms"])
        logger.info("Peak CPU RAM: %.1f MB", summary["metrics"]["peak_cpu_ram_mb"])
    else:
        logger.warning("No metrics computed for experiment %s (likely empty or failed results)", experiment_id)

    return summary


async def main() -> None:
    parser = argparse.ArgumentParser(description="MAMA 4x4 Experiment Matrix Runner")
    parser.add_argument("--all", action="store_true", help="Run all 16 configurations")
    parser.add_argument("--model", help="Specific model to run (e.g. qwen2.5:3b)")
    parser.add_argument("--config", help="Specific memory config to run (A, B, C, or D)")
    parser.add_argument("--resume", action="store_true", help="Skip already completed experiments")
    args = parser.parse_args()

    setup_logging(level="INFO", log_format="console")
    settings = get_settings()

    # Load frozen configuration
    config_file = Path("./experiments/benchmark_config.json")
    if not config_file.exists():
        raise FileNotFoundError("benchmark_config.json not found! Run freeze_benchmarks.py first.")

    with open(config_file, encoding="utf-8") as f:
        bench_config = json.load(f)

    # Resolve models & memory configs to run
    models = bench_config["models"]
    memory_configs = bench_config["memory_configs"]
    datasets = bench_config["datasets"]

    if not args.all and not args.model and not args.config:
        parser.print_help()
        return

    run_list = []
    for model in models:
        if args.model and model != args.model:
            continue
        for cfg_id, cfg_info in memory_configs.items():
            if args.config and cfg_id != args.config:
                continue
            run_list.append((model, cfg_id, cfg_info))

    if not run_list:
        print("No matching experiments selected. Check your --model or --config filters.")
        return

    print(f"Selected {len(run_list)} experiment(s) to run.")

    # Initialize SentenceTransformerEmbedder once
    embedder = SentenceTransformerEmbedder(
        model_name=bench_config["embedding_model"],
        device=bench_config["embedding_device"],
        cache_dir=Path("./experiments/.embedding_cache"),
        seed=bench_config["random_seed"],
    )

    matrix_summary = {}
    summary_path = Path("./experiments/matrix/matrix_summary.json")

    # Load existing matrix summary if resuming
    if args.resume and summary_path.exists():
        try:
            with open(summary_path, encoding="utf-8") as f:
                matrix_summary = json.load(f)
        except Exception:
            pass

    for model, cfg_id, cfg_info in run_list:
        safe_model = model.replace(":", "").replace(".", "")
        experiment_id = f"exp_{safe_model}_{cfg_id}"

        # Resume logic
        if args.resume:
            exp_summary_file = Path(f"./experiments/matrix/{experiment_id}/summary.json")
            if exp_summary_file.exists():
                print(f"Skipping completed experiment: {experiment_id}")
                try:
                    with open(exp_summary_file, encoding="utf-8") as f:
                        matrix_summary[experiment_id] = json.load(f)
                except Exception:
                    pass
                continue

        try:
            summary = await run_experiment(
                model, cfg_id, cfg_info, datasets, embedder, settings
            )
            matrix_summary[experiment_id] = summary
        except Exception as e:
            print(f"FAILED experiment {experiment_id}: {e}")
            logger.error("Failed to run experiment %s: %s", experiment_id, e, exc_info=True)

        # Periodically save matrix_summary
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(matrix_summary, f, indent=2)

    print(f"\nAll runs complete! Results saved in ./experiments/matrix/")


if __name__ == "__main__":
    asyncio.run(main())
