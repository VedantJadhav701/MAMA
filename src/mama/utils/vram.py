"""
VRAM Tracking Utility

Provides VRAM utilization metrics by querying nvidia-smi (if available)
or falling back to PyTorch's native CUDA memory tracking.
"""
from __future__ import annotations

import shutil
import subprocess
from typing import Any


def get_vram_usage_mb() -> float:
    """
    Get the current VRAM usage of the primary GPU in MB.

    Queries nvidia-smi first (to capture external LLM servers like Ollama),
    falling back to PyTorch memory allocation, and finally returning 0.0.
    """
    # 1. Query nvidia-smi
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
                timeout=2.0,
            )
            return float(res.stdout.strip())
        except Exception:
            pass

    # 2. PyTorch Fallback
    try:
        import torch
        if torch.cuda.is_available():
            # Return memory allocated in MB
            return float(torch.cuda.memory_allocated() / (1024 * 1024))
    except Exception:
        pass

    return 0.0
