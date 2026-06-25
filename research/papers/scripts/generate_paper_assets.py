"""
generate_paper_assets.py
Main entry point for generating all core publication figures and tables
from raw benchmark outputs for the MAMA research paper.
"""
from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import subprocess
import sys
from pathlib import Path
from urllib import request

# Import all plotting scripts
sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_architecture
import plot_benchmark
import plot_latency
import plot_memory_ablation


def get_ollama_version() -> str:
    """Attempt to query Ollama version from local server, fallback to CLI or default."""
    try:
        with request.urlopen("http://localhost:11434/api/version", timeout=1.0) as conn:
            data = json.loads(conn.read().decode("utf-8"))
            return data.get("version", "0.30.10")
    except Exception:
        pass

    try:
        res = subprocess.run(["ollama", "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=1.0)
        if res.returncode == 0:
            return res.stdout.strip().replace("ollama version is ", "")
    except Exception:
        pass

    return "0.30.10"


def write_table_files(stem: str, markdown: str, latex: str) -> None:
    """Helper to save table in both Markdown and LaTeX formats."""
    output_dir = Path("research/papers/tables")
    output_dir.mkdir(parents=True, exist_ok=True)

    md_path = output_dir / f"{stem}.md"
    tex_path = output_dir / f"{stem}.tex"

    md_path.write_text(markdown, encoding="utf-8")
    tex_path.write_text(latex, encoding="utf-8")
    print(f"Saved Table: {stem} (.md, .tex)")


def generate_table_1(data: dict) -> None:
    """Table 1 — Overall Experimental Results"""
    models = ["qwen2.5:3b", "gemma3:4b", "llama3.2:3b", "phi3:mini"]
    model_labels = {
        "qwen2.5:3b": "Qwen-2.5-3B",
        "gemma3:4b": "Gemma-3-4B",
        "llama3.2:3b": "Llama-3.2-3B",
        "phi3:mini": "Phi-3-Mini",
    }
    model_id_map = {
        "qwen2.5:3b": "qwen253b",
        "gemma3:4b": "gemma34b",
        "llama3.2:3b": "llama323b",
        "phi3:mini": "phi3mini",
    }
    configs = ["A", "B", "C", "D"]
    config_labels = {
        "A": "ReAct Only",
        "B": "ReAct + Working",
        "C": "ReAct + Working + Episodic",
        "D": "Full MAMA",
    }

    # Markdown Table
    md = [
        "| Model | Configuration | Success Rate | Memory Recall | Tool Accuracy | Latency (ms) | VRAM (MB) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |"
    ]
    
    # LaTeX Table
    tex = [
        r"\begin{table}[t]",
        r"\caption{Overall Experimental Results}",
        r"\label{tab:overall_results}",
        r"\centering",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Model & Configuration & Success Rate & Memory Recall & Tool Accuracy & Latency (ms) & VRAM (MB) \\",
        r"\midrule"
    ]

    for m in models:
        for c in configs:
            exp_id = f"exp_{model_id_map[m]}_{c}"
            if exp_id in data:
                metrics = data[exp_id].get("metrics", {})
                success = f"{metrics.get('task_success_rate', 0.0) * 100.0:.1f}%"
                recall = f"{metrics.get('memory_recall_accuracy', 0.0) * 100.0:.1f}%"
                tool_acc = f"{metrics.get('tool_selection_accuracy', 0.0) * 100.0:.1f}%"
                lat = f"{metrics.get('latency', {}).get('mean_ms', 0.0):.1f}"
                vram = f"{metrics.get('peak_vram_mb', 0.0):.1f}"

                md_row = f"| {model_labels[m]} | {config_labels[c]} | {success} | {recall} | {tool_acc} | {lat} | {vram} |"
                md.append(md_row)

                tex_row = f"{model_labels[m]} & {config_labels[c]} & {success} & {recall} & {tool_acc} & {lat} & {vram} \\\\"
                tex.append(tex_row)

    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")

    write_table_files("table_overall_results", "\n".join(md), "\n".join(tex))


def generate_table_2(data: dict) -> None:
    """Table 2 — Model Ablation Study (comparing models under Full MAMA and improvement over ReAct Only)"""
    models = ["qwen2.5:3b", "gemma3:4b", "llama3.2:3b", "phi3:mini"]
    model_labels = {
        "qwen2.5:3b": "Qwen-2.5-3B",
        "gemma3:4b": "Gemma-3-4B",
        "llama3.2:3b": "Llama-3.2-3B",
        "phi3:mini": "Phi-3-Mini",
    }
    model_id_map = {
        "qwen2.5:3b": "qwen253b",
        "gemma3:4b": "gemma34b",
        "llama3.2:3b": "llama323b",
        "phi3:mini": "phi3mini",
    }

    md = [
        "| Model | Success Rate (Full MAMA vs ReAct) | Recall | Latency (ms) | Average Steps | VRAM (MB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |"
    ]

    tex = [
        r"\begin{table}[t]",
        r"\caption{Model Performance under Full MAMA and delta relative to ReAct Only}",
        r"\label{tab:model_ablation}",
        r"\centering",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Model & Success Rate & Recall & Latency (ms) & Average Steps & VRAM (MB) \\",
        r"\midrule"
    ]

    for m in models:
        exp_react = f"exp_{model_id_map[m]}_A"
        exp_mama = f"exp_{model_id_map[m]}_D"

        if exp_react in data and exp_mama in data:
            m_react = data[exp_react].get("metrics", {})
            m_mama = data[exp_mama].get("metrics", {})

            # Calculate deltas
            ds = m_mama.get("task_success_rate", 0.0) - m_react.get("task_success_rate", 0.0)
            dr = m_mama.get("memory_recall_accuracy", 0.0) - m_react.get("memory_recall_accuracy", 0.0)
            dl = m_mama.get("latency", {}).get("mean_ms", 0.0) - m_react.get("latency", {}).get("mean_ms", 0.0)
            dsteps = m_mama.get("avg_steps_per_task", 0.0) - m_react.get("avg_steps_per_task", 0.0)
            dv = m_mama.get("peak_vram_mb", 0.0) - m_react.get("peak_vram_mb", 0.0)

            # String formats
            success_str = f"{m_mama.get('task_success_rate', 0.0)*100:.1f}% ({'+' if ds >= 0 else ''}{ds*100:.1f}%)"
            recall_str = f"{m_mama.get('memory_recall_accuracy', 0.0)*100:.1f}% ({'+' if dr >= 0 else ''}{dr*100:.1f}%)"
            latency_str = f"{m_mama.get('latency', {}).get('mean_ms', 0.0):.1f} ({'+' if dl >= 0 else ''}{dl:.1f})"
            steps_str = f"{m_mama.get('avg_steps_per_task', 0.0):.2f} ({'+' if dsteps >= 0 else ''}{dsteps:.2f})"
            vram_str = f"{m_mama.get('peak_vram_mb', 0.0):.1f} ({'+' if dv >= 0 else ''}{dv:.1f})"

            md.append(f"| {model_labels[m]} | {success_str} | {recall_str} | {latency_str} | {steps_str} | {vram_str} |")
            
            # LaTeX formatting requires escape characters for percent
            success_tex = success_str.replace("%", "\\%")
            recall_tex = recall_str.replace("%", "\\%")
            tex.append(f"{model_labels[m]} & {success_tex} & {recall_tex} & {latency_str} & {steps_str} & {vram_str} \\\\")

    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")

    write_table_files("table_model_ablation", "\n".join(md), "\n".join(tex))


def generate_table_3(data: dict) -> None:
    """Table 3 — Memory Ablation Study (aggregated system-wide across all models)"""
    models = ["qwen2.5:3b", "gemma3:4b", "llama3.2:3b", "phi3:mini"]
    model_id_map = {
        "qwen2.5:3b": "qwen253b",
        "gemma3:4b": "gemma34b",
        "llama3.2:3b": "llama323b",
        "phi3:mini": "phi3mini",
    }
    configs = ["A", "B", "C", "D"]
    config_labels = {
        "A": "ReAct Only",
        "B": "Working Memory",
        "C": "Working + Episodic",
        "D": "Full MAMA",
    }

    md = [
        "| Memory Configuration | Success Rate | Memory Recall | Latency (ms) | Average Steps |",
        "| :--- | :---: | :---: | :---: | :---: |"
    ]

    tex = [
        r"\begin{table}[t]",
        r"\caption{System-Wide Memory Ablation Study (Averaged Across All Models)}",
        r"\label{tab:memory_ablation}",
        r"\centering",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Memory Configuration & Success Rate & Memory Recall & Latency (ms) & Average Steps \\",
        r"\midrule"
    ]

    for c in configs:
        success_list = []
        recall_list = []
        latency_list = []
        steps_list = []

        for m in models:
            exp_id = f"exp_{model_id_map[m]}_{c}"
            if exp_id in data:
                metrics = data[exp_id].get("metrics", {})
                success_list.append(metrics.get("task_success_rate", 0.0))
                recall_list.append(metrics.get("memory_recall_accuracy", 0.0))
                latency_list.append(metrics.get("latency", {}).get("mean_ms", 0.0))
                steps_list.append(metrics.get("avg_steps_per_task", 0.0))

        # Calculate averages
        avg_success = (sum(success_list) / len(success_list)) * 100.0 if success_list else 0.0
        avg_recall = (sum(recall_list) / len(recall_list)) * 100.0 if recall_list else 0.0
        avg_latency = sum(latency_list) / len(latency_list) if latency_list else 0.0
        avg_steps = sum(steps_list) / len(steps_list) if steps_list else 0.0

        md.append(f"| {config_labels[c]} | {avg_success:.1f}% | {avg_recall:.1f}% | {avg_latency:.1f} | {avg_steps:.2f} |")
        tex.append(f"{config_labels[c]} & {avg_success:.1f}\\% & {avg_recall:.1f}\\% & {avg_latency:.1f} & {avg_steps:.2f} \\\\")

    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")

    write_table_files("table_memory_ablation", "\n".join(md), "\n".join(tex))


def generate_table_4() -> None:
    """Table 4 — Experimental Setup (reading from hardware_profile.json and config)"""
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    hw_file = project_root / "experiments" / "hardware_profile.json"
    cfg_file = project_root / "experiments" / "benchmark_config.json"

    # Default values in case files are missing
    cpu_model = "Intel Core i7-12700H"
    gpu_model = "NVIDIA GeForce RTX 3050 Laptop GPU"
    ram_gb = "16.0 GB"
    cuda_val = "Not available (CPU inference only)"
    python_ver = "3.11.5"
    ollama_ver = get_ollama_version()
    embedding_model = "all-MiniLM-L6-v2 (cached)"
    llm_models = "qwen2.5:3b, gemma3:4b, llama3.2:3b, phi3:mini"
    memory_backend = "FAISS (FlatL2 index)"
    frameworks = "LangGraph v0.2.0, PyTorch v2.11.0+cpu"

    # Load from hardware profile
    if hw_file.exists():
        try:
            with open(hw_file, encoding="utf-8") as f:
                hw = json.load(f)
            cpu_model = hw.get("cpu", {}).get("model", cpu_model)
            gpu_model = hw.get("gpu", {}).get("model", gpu_model)
            ram_gb = f"{hw.get('ram', {}).get('total_gb', 16.0):.1f} GB"
            python_ver = hw.get("python", {}).get("version", python_ver)
            
            pytorch_version = hw.get("pytorch", {}).get("version", "")
            if pytorch_version:
                frameworks = f"LangGraph v0.2.0, PyTorch {pytorch_version}"
        except Exception:
            pass

    # Load from benchmark config
    if cfg_file.exists():
        try:
            with open(cfg_file, encoding="utf-8") as f:
                cfg = json.load(f)
            embedding_model = f"{cfg.get('embedding_model', embedding_model)} (cached)"
            llm_models = ", ".join(cfg.get("models", []))
        except Exception:
            pass

    md = [
        "| Component / Setting | Specifications |",
        "| :--- | :--- |",
        f"| **Host CPU** | {cpu_model} |",
        f"| **Host GPU** | {gpu_model} (4 GB VRAM) |",
        f"| **System RAM** | {ram_gb} |",
        f"| **CUDA Support** | {cuda_val} |",
        f"| **Python Version** | {python_ver} |",
        f"| **Ollama Server** | {ollama_ver} |",
        f"| **Embedding Model** | {embedding_model} |",
        f"| **Evaluated LLMs** | {llm_models} |",
        f"| **Memory Backend** | {memory_backend} |",
        f"| **Frameworks** | {frameworks} |"
    ]

    tex = [
        r"\begin{table}[t]",
        r"\caption{Experimental Hardware & Software Environment Setup}",
        r"\label{tab:experimental_setup}",
        r"\centering",
        r"\begin{tabular}{ll}",
        r"\toprule",
        r"Component / Setting & Specifications \\",
        r"\midrule",
        f"Host CPU & {cpu_model} \\\\",
        f"Host GPU & {gpu_model} \\\\",
        f"System RAM & {ram_gb} \\\\",
        f"CUDA Support & {cuda_val} \\\\",
        f"Python Version & {python_ver} \\\\",
        f"Ollama Server & {ollama_ver} \\\\",
        f"Embedding Model & {embedding_model} \\\\",
        f"Evaluated LLMs & {llm_models} \\\\",
        f"Memory Backend & {memory_backend} \\\\",
        f"Frameworks & {frameworks} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}"
    ]

    write_table_files("table_experimental_setup", "\n".join(md), "\n".join(tex))


def main() -> None:
    # 1. Load Data
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    summary_path = project_root / "experiments" / "matrix" / "matrix_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"matrix_summary.json not found at {summary_path}")

    with open(summary_path, encoding="utf-8") as f:
        data = json.load(f)

    # 2. Run Plotting Scripts
    print("Generating Figures...")
    plot_architecture.draw_architecture()
    plot_benchmark.plot_benchmark()
    plot_latency.plot_latency()
    plot_memory_ablation.plot_memory_ablation()

    # 3. Generate Tables
    print("\nGenerating Tables...")
    generate_table_1(data)
    generate_table_2(data)
    generate_table_3(data)
    generate_table_4()

    print("\nAll publication assets successfully generated!")


if __name__ == "__main__":
    main()
