"""
MAMA Hardware Profile Collector

Captures comprehensive system metadata for experiment reproducibility.
Saves to experiments/hardware_profile.json and prints a formatted summary.

Usage:
    python experiments/hardware_profile.py
"""
from __future__ import annotations

import json
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def _run_cmd(args: list[str], timeout: float = 5.0) -> str | None:
    """Run a subprocess command and return stripped stdout, or None on failure."""
    try:
        result = subprocess.run(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
            timeout=timeout,
        )
        return result.stdout.strip()
    except Exception:
        return None


def get_cpu_info() -> dict:
    """Collect CPU model, core count, and frequency via psutil."""
    info: dict = {
        "model": platform.processor() or "Unknown",
        "physical_cores": None,
        "logical_cores": None,
        "frequency_mhz": None,
    }
    try:
        import psutil

        info["physical_cores"] = psutil.cpu_count(logical=False)
        info["logical_cores"] = psutil.cpu_count(logical=True)
        freq = psutil.cpu_freq()
        if freq:
            info["frequency_mhz"] = round(freq.current, 1)
    except ImportError:
        info["physical_cores"] = os.cpu_count()
        info["logical_cores"] = os.cpu_count()
    return info


def get_ram_info() -> dict:
    """Collect total system RAM via psutil."""
    info: dict = {"total_gb": None}
    try:
        import psutil

        mem = psutil.virtual_memory()
        info["total_gb"] = round(mem.total / (1024**3), 2)
    except ImportError:
        pass
    return info


def get_gpu_info() -> dict:
    """Collect GPU model and VRAM via nvidia-smi subprocess."""
    info: dict = {
        "model": None,
        "vram_total_mb": None,
        "vram_used_mb": None,
        "driver_version": None,
    }

    # GPU model
    model = _run_cmd(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader,nounits"]
    )
    if model:
        info["model"] = model.split("\n")[0].strip()

    # VRAM total
    vram_total = _run_cmd(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"]
    )
    if vram_total:
        try:
            info["vram_total_mb"] = int(vram_total.split("\n")[0].strip())
        except ValueError:
            pass

    # VRAM used
    vram_used = _run_cmd(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    )
    if vram_used:
        try:
            info["vram_used_mb"] = int(vram_used.split("\n")[0].strip())
        except ValueError:
            pass

    # Driver version
    driver = _run_cmd(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader,nounits"]
    )
    if driver:
        info["driver_version"] = driver.split("\n")[0].strip()

    return info


def get_pytorch_info() -> dict:
    """Collect PyTorch version and CUDA availability."""
    info: dict = {
        "version": None,
        "cuda_available": False,
        "cuda_version": None,
        "cudnn_version": None,
    }
    try:
        import torch

        info["version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda_version"] = torch.version.cuda
            info["cudnn_version"] = str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None
    except ImportError:
        pass
    return info


def get_git_commit() -> str | None:
    """Get current git commit hash."""
    return _run_cmd(["git", "rev-parse", "HEAD"])


def collect_profile() -> dict:
    """Collect the full hardware and software profile."""
    cpu = get_cpu_info()
    ram = get_ram_info()
    gpu = get_gpu_info()
    pytorch = get_pytorch_info()
    git_hash = get_git_commit()

    profile = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "cpu": cpu,
        "ram": ram,
        "gpu": gpu,
        "pytorch": pytorch,
        "git_commit": git_hash,
        "seeds": {
            "random": 42,
            "numpy": 42,
            "torch": 42,
        },
    }
    return profile


def print_summary(profile: dict) -> None:
    """Print a formatted summary of the hardware profile to stdout."""
    sep = "=" * 60
    print(f"\n{sep}")
    print("  MAMA Hardware Profile Summary")
    print(sep)

    print(f"\n  Timestamp:    {profile['timestamp']}")
    print(f"  Hostname:     {profile['hostname']}")

    os_info = profile["os"]
    print(f"\n  OS:           {os_info['system']} {os_info['release']}")
    print(f"  OS Version:   {os_info['version']}")
    print(f"  Architecture: {os_info['machine']}")

    py = profile["python"]
    print(f"\n  Python:       {py['version']} ({py['implementation']})")
    print(f"  Executable:   {py['executable']}")

    cpu = profile["cpu"]
    print(f"\n  CPU Model:    {cpu['model']}")
    print(f"  Cores:        {cpu['physical_cores']} physical / {cpu['logical_cores']} logical")
    if cpu["frequency_mhz"]:
        print(f"  Frequency:    {cpu['frequency_mhz']} MHz")

    ram = profile["ram"]
    if ram["total_gb"]:
        print(f"\n  RAM:          {ram['total_gb']} GB")

    gpu = profile["gpu"]
    if gpu["model"]:
        print(f"\n  GPU:          {gpu['model']}")
        if gpu["vram_total_mb"]:
            print(f"  VRAM:         {gpu['vram_total_mb']} MB total / {gpu['vram_used_mb']} MB used")
        if gpu["driver_version"]:
            print(f"  Driver:       {gpu['driver_version']}")
    else:
        print("\n  GPU:          Not detected (nvidia-smi unavailable)")

    pt = profile["pytorch"]
    if pt["version"]:
        print(f"\n  PyTorch:      {pt['version']}")
        print(f"  CUDA:         {'Available' if pt['cuda_available'] else 'Not available'}")
        if pt["cuda_version"]:
            print(f"  CUDA Version: {pt['cuda_version']}")
    else:
        print("\n  PyTorch:      Not installed")

    git = profile["git_commit"]
    print(f"\n  Git Commit:   {git or 'Not available'}")

    seeds = profile["seeds"]
    print(f"\n  Seeds:        random={seeds['random']}, numpy={seeds['numpy']}, torch={seeds['torch']}")

    print(f"\n{sep}\n")


def main() -> None:
    """Collect hardware profile and save to JSON."""
    profile = collect_profile()

    # Save to experiments/hardware_profile.json
    output_path = Path(__file__).parent / "hardware_profile.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)

    print(f"Hardware profile saved to: {output_path}")
    print_summary(profile)


if __name__ == "__main__":
    main()
