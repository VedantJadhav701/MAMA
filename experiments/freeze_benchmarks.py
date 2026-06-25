"""
MAMA Benchmark Freezer

Reads each benchmark tasks.json file, computes SHA256 checksums and task counts,
and writes experiments/benchmark_manifest.json to lock down dataset integrity.

Usage:
    python experiments/freeze_benchmarks.py
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path


DATASETS = ["memory", "reasoning", "planning", "tool_use"]


def compute_sha256(filepath: Path) -> str:
    """Compute SHA256 hex digest of a file."""
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha.update(chunk)
    return sha.hexdigest()


def count_tasks(filepath: Path) -> int:
    """Count the number of task entries in a benchmark JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        tasks = json.load(f)
    if not isinstance(tasks, list):
        raise ValueError(f"Expected a JSON array in {filepath}, got {type(tasks).__name__}")
    return len(tasks)


def main() -> None:
    """Generate benchmark_manifest.json with checksums and task counts."""
    project_root = Path(__file__).resolve().parent.parent
    benchmarks_dir = project_root / "benchmarks"
    output_path = Path(__file__).resolve().parent / "benchmark_manifest.json"

    manifest = {
        "version": "1.0",
        "created": date.today().isoformat(),
        "frozen": True,
        "note": "DO NOT MODIFY benchmark datasets after this manifest is created",
        "datasets": {},
    }

    for ds_name in DATASETS:
        task_file = benchmarks_dir / ds_name / "tasks.json"
        if not task_file.exists():
            print(f"WARNING: {task_file} not found, skipping.")
            continue

        rel_path = f"benchmarks/{ds_name}/tasks.json"
        sha = compute_sha256(task_file)
        n_tasks = count_tasks(task_file)

        manifest["datasets"][ds_name] = {
            "path": rel_path,
            "sha256": sha,
            "task_count": n_tasks,
        }

        print(f"  {ds_name}: {n_tasks} tasks, SHA256={sha[:16]}...")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nBenchmark manifest saved to: {output_path}")


if __name__ == "__main__":
    main()
