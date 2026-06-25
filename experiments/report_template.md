# MAMA Research Validation Benchmark Report

> **Title**: *MAMA: Memory-Augmented Mamba Agents for Long-Horizon Autonomous Decision Making*
> **Experiment Timestamp**: {{ TIMESTAMP }}
> **Hardware Profile**: Windows 11 | RTX 3050 Laptop GPU (4GB VRAM) | AMD/Intel CPU

---

## 1. Executive Summary

This report aggregates the results of running the MAMA v1 evaluation suite. We evaluate three primary baselines across four distinct task suites (Memory, Reasoning, Planning, Tool Use) to measure execution success, retrieval accuracy, latency profiles, and VRAM footprints under strict consumer hardware limitations.

---

## 2. Comparative Performance Matrix

| Metric | Baseline 1: ReAct Only | Baseline 2: ReAct + Memory | Baseline 3: MAMA v1 | Target / Goal |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Task Success Rate** | {{ REACT_SUCCESS }}% | {{ MEM_SUCCESS }}% | {{ MAMA_SUCCESS }}% | **> 85%** |
| **Memory Recall Accuracy (10)** | {{ REACT_REC_10 }}% | {{ MEM_REC_10 }}% | {{ MAMA_REC_10 }}% | **100%** |
| **Memory Recall Accuracy (50)** | {{ REACT_REC_50 }}% | {{ MEM_REC_50 }}% | {{ MAMA_REC_50 }}% | **> 90%** |
| **Memory Recall Accuracy (100)**| {{ REACT_REC_100 }}%| {{ MEM_REC_100 }}%| {{ MAMA_REC_100 }}%| **> 80%** |
| **Tool Selection Accuracy**   | {{ REACT_TOOL }}%   | {{ MEM_TOOL }}%   | {{ MAMA_TOOL }}%   | **> 95%** |
| **Average Steps Per Task**    | {{ REACT_STEPS }}   | {{ MEM_STEPS }}   | {{ MAMA_STEPS }}   | **< 4.0** |
| **Average End-to-End Latency**| {{ REACT_LAT }} ms   | {{ MEM_LAT }} ms   | {{ MAMA_LAT }} ms   | **< 2000 ms** |
| **Memory Retrieval Latency**  | 0.0 ms               | {{ MEM_MEM_LAT }} ms| {{ MAMA_MEM_LAT }} ms| **< 15 ms** |
| **Peak GPU VRAM Usage**       | {{ REACT_VRAM }} MB  | {{ MEM_VRAM }} MB  | {{ MAMA_VRAM }} MB  | **< 3500 MB** |

---

## 3. Analysis & Key Findings

### 3.1 Long-Horizon Memory Recall
- **Findings**: Discuss how recall scales as distractions increase from 10 to 100 entries.
- **Ablation Insight**: Analyze the impact of moving from no memory (ReAct) to Working+Episodic (Baseline 2) and full consolidation (MAMA v1).

### 3.2 Tool Selection Precision
- **Findings**: Evaluate how accurately the model chooses between `calculator`, `wiki_lookup`, and `file_ops`.
- **Ablation Insight**: Check if memory retrieval improves tool accuracy by providing necessary background context.

### 3.3 Latency & VRAM Efficiency
- **Findings**: Compare execution timings and model load latency.
- **Ablation Insight**: Evaluate if the FAISS CPU search overhead is negligible compared to Ollama LLM execution times (confirming the GA107/RTX 3050 VRAM budget hypothesis).

---

## 4. Reproducibility Settings
```json
{{ CONFIG_JSON }}
```
