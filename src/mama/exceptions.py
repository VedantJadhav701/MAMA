"""
MAMA Exception Hierarchy

Structured exceptions for clean error handling and benchmarking.
Every exception carries a context dict so failures in benchmark
runs preserve their diagnostic metadata.
"""
from __future__ import annotations

from typing import Any


class MAMAError(Exception):
    """Base exception for all MAMA errors."""

    def __init__(self, message: str, context: dict[str, Any] | None = None):
        super().__init__(message)
        self.context = context or {}


# ── LLM Errors ────────────────────────────────────────────────


class LLMError(MAMAError):
    """Raised when the LLM provider fails."""


class LLMConnectionError(LLMError):
    """Raised when cannot connect to LLM provider."""


class LLMTimeoutError(LLMError):
    """Raised when LLM request times out."""


# ── Memory Errors ─────────────────────────────────────────────


class MemoryStoreError(MAMAError):
    """Raised when memory operations fail."""


class MemoryCapacityError(MemoryStoreError):
    """Raised when memory capacity is exceeded."""


class MemoryNotFoundError(MemoryStoreError):
    """Raised when a memory entry is not found."""


# ── Tool Errors ───────────────────────────────────────────────


class ToolError(MAMAError):
    """Raised when tool execution fails."""


class ToolNotFoundError(ToolError):
    """Raised when a requested tool is not registered."""


class ToolExecutionError(ToolError):
    """Raised when a tool fails during execution."""


# ── Planning Errors ───────────────────────────────────────────


class PlanningError(MAMAError):
    """Raised when the planning module fails."""


class MaxStepsExceededError(PlanningError):
    """Raised when the ReAct loop exceeds max steps."""


# ── Config Errors ─────────────────────────────────────────────


class ConfigError(MAMAError):
    """Raised when configuration is invalid."""
