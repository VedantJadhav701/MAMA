"""
MAMA Configuration

All configuration flows through Pydantic Settings.
Supports .env files, environment variables, and programmatic overrides.

Every experiment run should call ``settings.to_experiment_config()`` and
persist the result alongside benchmark outputs for full reproducibility.
"""
from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class MAMASettings(BaseSettings):
    """Central configuration for the MAMA agent."""

    model_config = SettingsConfigDict(
        env_prefix="MAMA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── LLM Provider ───────────────────────────────────────
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    llm_temperature: float = 0.7
    llm_max_tokens: int = 2048
    llm_timeout_seconds: float = 120.0

    # ── Embeddings ─────────────────────────────────────────
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_device: str = "cpu"
    embedding_dimension: int = 384

    # ── Memory ─────────────────────────────────────────────
    faiss_index_path: Path = Path("./data/indices/mama.index")
    working_memory_capacity: int = 20
    episodic_memory_max_entries: int = 1000
    memory_decay_rate: float = 0.01
    memory_consolidation_threshold: float = 0.7

    # ── Planning ───────────────────────────────────────────
    max_react_steps: int = 10

    # ── Skills ─────────────────────────────────────────────
    skills_path: Path = Path("./data/skills")

    # ── API ────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # ── Logging ────────────────────────────────────────────
    log_level: str = "INFO"
    log_format: str = "console"  # "console" | "json"

    # ── Research / Benchmarking ────────────────────────────
    experiment_id: str = "default"
    random_seed: int = 42
    enable_metrics: bool = True
    metrics_output_path: Path = Path("./experiments")

    def to_experiment_config(self) -> dict:
        """Serialize full config for experiment reproducibility."""
        return self.model_dump(mode="json")


def get_settings(**overrides) -> MAMASettings:
    """Factory function. Accepts keyword overrides for testing."""
    return MAMASettings(**overrides)
