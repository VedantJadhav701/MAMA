"""
Figure 2 — Overall Benchmark Performance Plotter
Loads data from matrix_summary.json and generates grouped bar charts for:
- Task Success
- Memory Recall
- Tool Accuracy
across the 4 models and 4 memory configurations.
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# IEEE/ACM Paper Style Defaults
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.size"] = 10
plt.rcParams["text.usetex"] = False


def plot_benchmark() -> None:
    # 1. Load Data
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    summary_path = project_root / "experiments" / "matrix" / "matrix_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"matrix_summary.json not found at {summary_path}")

    with open(summary_path, encoding="utf-8") as f:
        data = json.load(f)

    # Define models, configs, and metrics
    models = ["qwen2.5:3b", "gemma3:4b", "llama3.2:3b", "phi3:mini"]
    configs = ["A", "B", "C", "D"]
    config_labels = ["ReAct Only", "ReAct + Working", "ReAct + Working + Episodic", "Full MAMA"]
    
    # Map model string to their ID format in JSON
    model_id_map = {
        "qwen2.5:3b": "qwen253b",
        "gemma3:4b": "gemma34b",
        "llama3.2:3b": "llama323b",
        "phi3:mini": "phi3mini",
    }

    # Extract metrics
    # Structure: metric -> model -> config -> value
    success_rates = {m: {c: 0.0 for c in configs} for m in models}
    recalls = {m: {c: 0.0 for c in configs} for m in models}
    tool_accs = {m: {c: 0.0 for c in configs} for m in models}

    for m in models:
        for c in configs:
            exp_id = f"exp_{model_id_map[m]}_{c}"
            if exp_id in data:
                metrics = data[exp_id].get("metrics", {})
                # convert to percentage
                success_rates[m][c] = metrics.get("task_success_rate", 0.0) * 100.0
                recalls[m][c] = metrics.get("memory_recall_accuracy", 0.0) * 100.0
                tool_accs[m][c] = metrics.get("tool_selection_accuracy", 0.0) * 100.0

    # 2. Plotting
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True)

    # Colors: Professional IEEE grayscale/blue-gray theme
    colors = ["#cccccc", "#a6c8e0", "#639bc3", "#1f5f8b"]

    x = np.arange(len(models))
    width = 0.18  # width of the bars

    # Labels for x-axis (use readable names)
    x_labels = ["Qwen-2.5-3B", "Gemma-3-4B", "Llama-3.2-3B", "Phi-3-Mini"]

    metrics_data = [success_rates, recalls, tool_accs]
    titles = ["Task Success Rate", "Memory Recall Accuracy", "Tool Selection Accuracy"]
    y_label = "Accuracy (%)"

    for i, ax in enumerate(axes):
        m_data = metrics_data[i]
        
        # Plot bars for each configuration
        rects = []
        for j, c in enumerate(configs):
            vals = [m_data[model][c] for model in models]
            rect = ax.bar(x + (j - 1.5) * width, vals, width, label=config_labels[j], color=colors[j], edgecolor="black", linewidth=0.5)
            rects.append(rect)

        ax.set_title(titles[i], fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=15, ha="right")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        
        if i == 0:
            ax.set_ylabel(y_label, fontsize=10)

    # Add single legend at the bottom
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1), frameon=True)

    output_dir = Path("research/papers/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()
    plt.savefig(output_dir / "figure_benchmark.png", dpi=300, bbox_inches="tight")
    plt.savefig(output_dir / "figure_benchmark.svg", bbox_inches="tight")
    plt.close()
    print(f"Saved Figure 2 (Benchmark Performance) to {output_dir}")


if __name__ == "__main__":
    plot_benchmark()
