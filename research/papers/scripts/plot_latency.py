"""
Figure 3 — Latency & Resource Efficiency Plotter
Generates two vertical plots:
- Top: Average End-to-End Latency (ms)
- Bottom: Peak GPU VRAM (MB)
Comparing all 4 models and 4 configurations.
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


def plot_latency() -> None:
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

    # Extract metrics
    latencies = {m: {c: 0.0 for c in configs} for m in models}
    vrams = {m: {c: 0.0 for c in configs} for m in models}

    for m in models:
        for c in configs:
            exp_id = f"exp_{model_id_map[m]}_{c}"
            if exp_id in data:
                metrics = data[exp_id].get("metrics", {})
                latencies[m][c] = metrics.get("latency", {}).get("mean_ms", 0.0)
                vrams[m][c] = metrics.get("peak_vram_mb", 0.0)

    # 2. Plotting
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7.5), sharex=True)

    # Colors: Professional IEEE theme
    colors = ["#cccccc", "#a6c8e0", "#639bc3", "#1f5f8b"]

    x = np.arange(len(models))
    width = 0.18

    x_labels = ["Qwen-2.5-3B", "Gemma-3-4B", "Llama-3.2-3B", "Phi-3-Mini"]

    # Top: Latency
    for j, c in enumerate(configs):
        vals = [latencies[model][c] for model in models]
        ax1.bar(x + (j - 1.5) * width, vals, width, label=config_labels[j], color=colors[j], edgecolor="black", linewidth=0.5)

    ax1.set_title("Average End-to-End Latency", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Latency (ms)", fontsize=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=9)

    # Bottom: VRAM
    for j, c in enumerate(configs):
        vals = [vrams[model][c] for model in models]
        ax2.bar(x + (j - 1.5) * width, vals, width, label=config_labels[j], color=colors[j], edgecolor="black", linewidth=0.5)

    # Draw GPU VRAM Limit line (4096 MB for RTX 3050)
    ax2.axhline(4096, color="#d9534f", linestyle="--", lw=1.5, label="GPU Limit (4 GB)")

    ax2.set_title("Peak GPU VRAM Utilization", fontsize=11, fontweight="bold")
    ax2.set_ylabel("VRAM (MB)", fontsize=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    
    # Place legend for bottom plot including the GPU Limit
    ax2.legend(loc="upper right", fontsize=9)

    output_dir = Path("research/papers/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()
    plt.savefig(output_dir / "figure_latency_resource.png", dpi=300, bbox_inches="tight")
    plt.savefig(output_dir / "figure_latency_resource.svg", bbox_inches="tight")
    plt.close()
    print(f"Saved Figure 3 (Latency & VRAM) to {output_dir}")


if __name__ == "__main__":
    plot_latency()
