"""
MAMA Domain Models

Core data structures shared across all modules.
Designed for research reproducibility and benchmarking.
Every model is JSON-serializable for experiment logging.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ── Helpers ───────────────────────────────────────────────────


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return str(uuid.uuid4())


# ── Enumerations ──────────────────────────────────────────────


class Role(str, Enum):
    """Message role in a conversation."""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class MemoryType(str, Enum):
    """Tier in the Titans-inspired three-tier memory."""
    WORKING = "working"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"


# ── Messages ──────────────────────────────────────────────────


class Message(BaseModel):
    """A single message in the conversation."""
    role: Role
    content: str
    timestamp: datetime = Field(default_factory=_utcnow)
    metadata: dict[str, Any] = Field(default_factory=dict)


# ── Memory ────────────────────────────────────────────────────


class MemoryEntry(BaseModel):
    """A single memory record across any memory tier."""
    id: str = Field(default_factory=_uuid)
    content: str
    embedding: list[float] | None = None
    memory_type: MemoryType = MemoryType.SEMANTIC
    timestamp: datetime = Field(default_factory=_utcnow)
    access_count: int = 0
    importance: float = 0.0
    decay_factor: float = 1.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemorySearchResult(BaseModel):
    """Result from a memory search query."""
    entry: MemoryEntry
    score: float
    rank: int


# ── Tools ─────────────────────────────────────────────────────


class ToolCall(BaseModel):
    """A request to invoke a tool."""
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """The result of a tool invocation."""
    tool_name: str
    output: str
    success: bool = True
    error: str | None = None
    execution_time_ms: float = 0.0


# ── Agent Actions ─────────────────────────────────────────────


class AgentAction(BaseModel):
    """A single agent action (ReAct step output)."""
    thought: str
    action: ToolCall | None = None
    is_final: bool = False
    answer: str | None = None


class ReActStep(BaseModel):
    """A complete Thought → Action → Observation triple."""
    step_number: int
    thought: str
    action: ToolCall | None = None
    observation: str | None = None
    timestamp: datetime = Field(default_factory=_utcnow)


# ── LLM ───────────────────────────────────────────────────────


class LLMResponse(BaseModel):
    """
    Standardized LLM response.

    Captures token counts and latency for benchmarking
    regardless of which provider produced the response.
    """
    content: str
    model: str
    provider: str = "ollama"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


# ── Benchmarking ──────────────────────────────────────────────


class BenchmarkResult(BaseModel):
    """Result from a single benchmark run for experiment tracking."""
    experiment_id: str
    task_name: str
    success: bool
    steps: int = 0
    total_latency_ms: float = 0.0
    memory_entries_used: int = 0
    tools_called: int = 0
    llm_calls: int = 0
    total_tokens: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=_utcnow)
