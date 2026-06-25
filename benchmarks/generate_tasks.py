"""
Generate Benchmark Datasets

Generates JSON task definitions for MAMA Research Validation.
Creates directories and task suites for Memory, Reasoning, Planning, and Tool Use.
"""
from __future__ import annotations

import json
from pathlib import Path


def generate_distractors(n: int) -> list[str]:
    """Generate n dummy facts as memory distractors."""
    return [
        f"Fact {i}: The temperature in sensor {i} is {10 + i * 0.5} degrees Celsius."
        for i in range(1, n + 1)
    ]


def main() -> None:
    base_dir = Path("./benchmarks")

    # ── Memory Tasks ───────────────────────────────────────────────
    mem_dir = base_dir / "memory"
    mem_dir.mkdir(parents=True, exist_ok=True)

    # recall_10: 9 distractors + 1 target fact
    facts_10 = generate_distractors(9)
    facts_10.append("Fact Target: The secret code for the safe is '8492'.")
    
    # recall_50: 49 distractors + 1 target fact
    facts_50 = generate_distractors(49)
    facts_50.append("Fact Target: The passcode to terminal 3 is 'thermo_agent'.")

    # recall_100: 99 distractors + 1 target fact
    facts_100 = generate_distractors(99)
    facts_100.append("Fact Target: The project manager's codename is 'Antigravity'.")

    memory_tasks = [
        {
            "id": "recall_10",
            "query": "What is the secret code for the safe?",
            "setup_facts": facts_10,
            "expected_answer_contains": ["8492"],
            "expected_tools": [],
        },
        {
            "id": "recall_50",
            "query": "What is the passcode to terminal 3?",
            "setup_facts": facts_50,
            "expected_answer_contains": ["thermo_agent"],
            "expected_tools": [],
        },
        {
            "id": "recall_100",
            "query": "What is the project manager's codename?",
            "setup_facts": facts_100,
            "expected_answer_contains": ["Antigravity"],
            "expected_tools": [],
        },
    ]
    (mem_dir / "tasks.json").write_text(json.dumps(memory_tasks, indent=2))

    # ── Reasoning Tasks ────────────────────────────────────────────
    reason_dir = base_dir / "reasoning"
    reason_dir.mkdir(parents=True, exist_ok=True)

    reasoning_tasks = [
        {
            "id": "arithmetic",
            "query": (
                "A Mamba model processes 1024 tokens in 15 ms. "
                "Assuming processing speed scales linearly with token length, "
                "calculate the time taken to process 8192 tokens. Use the calculator."
            ),
            "setup_facts": [],
            "expected_answer_contains": ["120"],
            "expected_tools": ["calculator"],
        },
        {
            "id": "multi_hop_qa",
            "query": (
                "Determine the capital of the country where Guido van Rossum was born. "
                "First look up Guido's birth country, then look up the capital of that country."
            ),
            "setup_facts": [],
            "expected_answer_contains": ["Amsterdam"],
            "expected_tools": ["wiki_lookup"],
        },
        {
            "id": "planning",
            "query": (
                "Write 'reproducible research' to a file named 'output.txt' and read the "
                "content back using the file operations tool to verify success."
            ),
            "setup_facts": [],
            "expected_answer_contains": ["reproducible research"],
            "expected_tools": ["file_ops"],
        },
    ]
    (reason_dir / "tasks.json").write_text(json.dumps(reasoning_tasks, indent=2))

    # ── Planning Tasks ─────────────────────────────────────────────
    plan_dir = base_dir / "planning"
    plan_dir.mkdir(parents=True, exist_ok=True)

    planning_tasks = [
        {
            "id": "multi_step_math",
            "query": (
                "Evaluate the formula ((12 * 8) + 14) / 2 step by step using the calculator."
            ),
            "setup_facts": [],
            "expected_answer_contains": ["55"],
            "expected_tools": ["calculator"],
        },
        {
            "id": "knowledge_chain",
            "query": (
                "Look up Python, look up FAISS, and then explain if FAISS is written in Python."
            ),
            "setup_facts": [],
            "expected_answer_contains": ["vector", "similarity"],
            "expected_tools": ["wiki_lookup"],
        },
    ]
    (plan_dir / "tasks.json").write_text(json.dumps(planning_tasks, indent=2))

    # ── Tool Tasks ─────────────────────────────────────────────────
    tool_dir = base_dir / "tool_use"
    tool_dir.mkdir(parents=True, exist_ok=True)

    tool_tasks = [
        {
            "id": "calculator_only",
            "query": "Evaluate (4096 / 16) * 3 using the calculator.",
            "setup_facts": [],
            "expected_answer_contains": ["768"],
            "expected_tools": ["calculator"],
        },
        {
            "id": "retrieval_only",
            "query": "Look up 'Mamba' in the wiki.",
            "setup_facts": [],
            "expected_answer_contains": ["linear-time", "state-space"],
            "expected_tools": ["wiki_lookup"],
        },
        {
            "id": "file_ops_only",
            "query": "Write the content 'hello world' to a file named 'hello.txt' and read it back.",
            "setup_facts": [],
            "expected_answer_contains": ["hello world"],
            "expected_tools": ["file_ops"],
        },
    ]
    (tool_dir / "tasks.json").write_text(json.dumps(tool_tasks, indent=2))

    print("Successfully generated all benchmark datasets under ./benchmarks/")


if __name__ == "__main__":
    main()
