"""
Figure 4 — Memory Ablation Study Plotter
Generates line charts showing the effect of memory configs:
- ReAct Only (Config A)
- ReAct + Working (Config B)
- ReAct + Working + Episodic (Config C)
- Full MAMA (Config D)
across three metrics:
- Success Rate
- Average Steps
- Latency
with one line per model.
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt

# IEEE/ACM Paper Style Defaults
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.size"] = 10
plt.rcParams["text.usetex"] = False


def plot_memory_ablation() -> None:
    # 1. Load Data
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    summary_path = project_root / "experiments" / "matrix" / "matrix_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"matrix_summary.json not found at {summary_path}")

    with open(summary_path, encoding="utf-8") as f:
        data = json.load(f)

    # Define models, configs, and labels
    models = ["qwen2.5:3b", "gemma3:4b", "llama3.2:3b", "phi3:mini"]
    configs = ["A", "B", "C", "D"]
    config_labels = ["ReAct Only", "ReAct + Working", "ReAct + Working + Episodic", "Full MAMA"]
    
    model_id_map = {
        "qwen2.5:3b": "qwen253b",
        "gemma3:4b": "gemma34b",
        "llama3.2:3b": "llama323b",
        "phi3:mini": "phi3mini",
    }
    
    model_display_names = {
        "qwen2.5:3b": "Qwen-2.5-3B",
        "gemma3:4b": "Gemma-3-4B",
        "llama3.2:3b": "Llama-3.2-3B",
        "phi3:mini": "Phi-3-Mini",
    }

    # Extract metrics
    success_rates = {m: [] for m in models}
    avg_steps = {m: [] for m in models}
    latencies = {m: [] for m in models}

    for m in models:
        for c in configs:
            exp_id = f"exp_{model_id_map[m]}_{c}"
            if exp_id in data:
                metrics = data[exp_id].get("metrics", {})
                success_rates[m].append(metrics.get("task_success_rate", 0.0) * 100.0)
                avg_steps[m].append(metrics.get("avg_steps_per_task", 0.0))
                latencies[m].append(metrics.get("latency", {}).get("mean_ms", 0.0))

    # 2. Plotting
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 4.2))

    # Line styles and markers for black-and-white print compatibility
    markers = ["o", "s", "^", "D"]
    linestyles = ["-", "--", "-.", ":"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    x = [0, 1, 2, 3]

    for i, m in enumerate(models):
        label = model_display_names[m]
        
        # Panel 1: Success Rate
        ax1.plot(x, success_rates[m], label=label, marker=markers[i], linestyle=linestyles[i], color=colors[i], lw=1.5, ms=6)
        
        # Panel 2: Average Steps
        ax2.plot(x, avg_steps[m], label=label, marker=markers[i], linestyle=linestyles[i], color=colors[i], lw=1.5, ms=6)
        
        # Panel 3: Latency
        ax3.plot(x, latencies[m], label=label, marker=markers[i], linestyle=linestyles[i], color=colors[i], lw=1.5, ms=6)

    # Styling panel 1 (Success Rate)
    ax1.set_title("Task Success Rate", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Success Rate (%)", fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(config_labels, rotation=15, ha="right", fontsize=9)
    ax1.set_ylim(0, 105)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Styling panel 2 (Average Steps)
    ax2.set_title("Average Steps per Task", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Steps", fontsize=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(config_labels, rotation=15, ha="right", fontsize=9)
    ax2.set_ylim(0.8, 3.5)
    ax2.grid(True, linestyle="--", alpha=0.5)

    # Styling panel 3 (Latency)
    ax3.set_title("Average End-to-End Latency", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Latency (ms)", fontsize=10)
    ax3.set_xticks(x)
    ax3.set_xticklabels(config_labels, rotation=15, ha="right", fontsize=9)
    ax3.set_ylim(0, 25000)
    ax3.grid(True, linestyle="--", alpha=0.5)

    # Shared Legend at the bottom
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12), frameon=True)

    output_dir = Path("research/papers/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()
    plt.savefig(output_dir / "figure_memory_ablation.png", dpi=300, bbox_inches="tight")
    plt.savefig(output_dir / "figure_memory_ablation.svg", bbox_inches="tight")
    plt.close()
    print(f"Saved Figure 4 (Memory Ablation Study) to {output_dir}")


if __name__ == "__main__":
    plot_memory_ablation()
