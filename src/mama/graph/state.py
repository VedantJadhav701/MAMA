"""
MAMA Agent State

Defines the ``AgentState`` TypedDict consumed by the LangGraph workflow.
This is the **single source of truth** that flows through every graph
node.  Fields annotated with ``Annotated[list, add]`` use the ``add``
reducer — new items are *appended* rather than replaced.

All benchmarking-relevant counters (``total_llm_calls``, ``total_tokens``)
live here so every experiment run can report them from the final state.
"""
from __future__ import annotations

from operator import add
from typing import Annotated, Any, TypedDict

from mama.schemas import (
    MemorySearchResult,
    Message,
    ReActStep,
    ToolResult,
)


class AgentState(TypedDict, total=False):
    """
    LangGraph state flowing through the MAMA workflow.

    Nodes read the fields they need and write their outputs.
    LangGraph merges writes automatically.
    """

    # ── Input ──────────────────────────────────────────────
    messages: Annotated[list[Message], add]
    query: str

    # ── Memory Context ─────────────────────────────────────
    memory_context: list[MemorySearchResult]
    working_memory: list[str]

    # ── ReAct Loop ─────────────────────────────────────────
    react_steps: Annotated[list[ReActStep], add]
    current_thought: str
    current_step: int

    # ── Tool Results ───────────────────────────────────────
    tool_results: Annotated[list[ToolResult], add]

    # ── Output ─────────────────────────────────────────────
    final_answer: str
    should_continue: bool

    # ── Benchmarking Metadata ──────────────────────────────
    experiment_id: str
    total_llm_calls: int
    total_tokens: int
    metadata: dict[str, Any]
