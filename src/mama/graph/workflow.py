"""
MAMA LangGraph Workflow

Compiles the full ReAct agent into a runnable ``StateGraph``.

Flow::

    START → retrieve_memory → reason ─┬─ (tool needed) → execute_tool ──┐
                                      │                                 │
                                      │          ┌──────────────────────┘
                                      │          ↓
                                      │        reason  (loop)
                                      │
                                      └─ (final answer) → update_memory → END
"""
from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from mama.agents.react_agent import ReActAgent
from mama.graph.nodes import (
    make_execute_tool_node,
    make_reason_node,
    make_retrieve_memory_node,
    make_should_continue,
    make_update_memory_node,
)
from mama.graph.state import AgentState
from mama.memory.manager import MemoryManager
from mama.reasoning.base import LLMProvider
from mama.tools.base import ToolExecutor, ToolRegistry


def build_workflow(
    memory: MemoryManager,
    llm: LLMProvider,
    tools: ToolRegistry,
    max_steps: int = 10,
) -> Any:
    """
    Build and compile the MAMA agent workflow.

    Returns a compiled LangGraph that accepts an ``AgentState``
    dict and runs the full ReAct loop with memory integration.
    """
    agent = ReActAgent(llm=llm, tools=tools, max_steps=max_steps)
    executor = ToolExecutor(tools)

    # ── Nodes ──────────────────────────────────────────────
    graph = StateGraph(AgentState)

    graph.add_node("retrieve_memory", make_retrieve_memory_node(memory))
    graph.add_node("reason", make_reason_node(agent))
    graph.add_node("execute_tool", make_execute_tool_node(executor))
    graph.add_node("update_memory", make_update_memory_node(memory))

    # ── Edges ──────────────────────────────────────────────
    graph.add_edge(START, "retrieve_memory")
    graph.add_edge("retrieve_memory", "reason")
    graph.add_conditional_edges(
        "reason",
        make_should_continue(max_steps),
        {
            "execute_tool": "execute_tool",
            "update_memory": "update_memory",
        },
    )
    graph.add_edge("execute_tool", "reason")  # loop back
    graph.add_edge("update_memory", END)

    return graph.compile()
