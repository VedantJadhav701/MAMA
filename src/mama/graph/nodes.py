"""
MAMA LangGraph Nodes

Each function is a graph node: takes ``AgentState``, returns a
partial state-update dict.  Dependencies are injected via factory
closures (``make_*`` functions).
"""
from __future__ import annotations

import logging
from typing import Any, Callable

from mama.agents.react_agent import ReActAgent
from mama.exceptions import MaxStepsExceededError
from mama.graph.state import AgentState
from mama.memory.manager import MemoryManager
from mama.schemas import Message, ReActStep, Role, ToolResult
from mama.tools.base import ToolExecutor

logger = logging.getLogger(__name__)


# ── Node Factories ─────────────────────────────────────────────


def make_retrieve_memory_node(
    memory: MemoryManager,
) -> Callable[[AgentState], Any]:
    """Memory retrieval at the start of every turn."""

    async def retrieve_memory(state: AgentState) -> dict[str, Any]:
        query = state["query"]
        results = await memory.retrieve(query, top_k=5)
        working = [m.content for m in memory.working.get_recent(10)]

        logger.info(
            "Retrieved %d memories for: %.50s…", len(results), query,
        )
        return {
            "memory_context": results,
            "working_memory": working,
        }

    return retrieve_memory


def make_reason_node(
    agent: ReActAgent,
) -> Callable[[AgentState], Any]:
    """One ReAct iteration: read state → call LLM → emit next step."""

    async def reason(state: AgentState) -> dict[str, Any]:
        query = state["query"]

        # ── Build memory strings ───────────────────────────
        mem_strs: list[str] = []
        for w in state.get("working_memory", []):
            mem_strs.append(f"[conversation] {w}")
        for r in state.get("memory_context", []):
            mem_strs.append(r.entry.content)

        # ── Collect history / observations ─────────────────
        steps = state.get("react_steps", [])
        tool_results = state.get("tool_results", [])
        observations = [
            r.output if r.success else f"Error: {r.error}"
            for r in tool_results
        ]

        # ── Run one ReAct step ─────────────────────────────
        try:
            action, llm_resp = await agent.step(
                query, mem_strs, steps, observations,
            )
        except MaxStepsExceededError:
            last_thought = state.get("current_thought", "")
            return {
                "should_continue": False,
                "final_answer": (
                    f"I reached the reasoning limit. Best answer so far: "
                    f"{last_thought}"
                ),
                "current_step": state.get("current_step", 0) + 1,
                "total_llm_calls": state.get("total_llm_calls", 0),
                "total_tokens": state.get("total_tokens", 0),
            }

        new_step = ReActStep(
            step_number=state.get("current_step", 0) + 1,
            thought=action.thought,
            action=action.action,
        )

        logger.info(
            "Step %d | final=%s | thought=%.60s…",
            new_step.step_number, action.is_final, action.thought,
        )

        return {
            "react_steps": [new_step],
            "current_thought": action.thought,
            "current_step": new_step.step_number,
            "should_continue": not action.is_final,
            "final_answer": action.answer or "",
            "total_llm_calls": state.get("total_llm_calls", 0) + 1,
            "total_tokens": (
                state.get("total_tokens", 0)
                + llm_resp.prompt_tokens
                + llm_resp.completion_tokens
            ),
        }

    return reason


def make_execute_tool_node(
    executor: ToolExecutor,
) -> Callable[[AgentState], Any]:
    """Execute the tool requested by the last reasoning step."""

    async def execute_tool(state: AgentState) -> dict[str, Any]:
        steps = state.get("react_steps", [])
        if not steps or steps[-1].action is None:
            return {
                "tool_results": [
                    ToolResult(
                        tool_name="none",
                        output="No action to execute.",
                        success=False,
                    )
                ]
            }

        result = await executor.execute(steps[-1].action)
        logger.info(
            "Tool %s → %s (%.1f ms)",
            result.tool_name,
            "OK" if result.success else "FAIL",
            result.execution_time_ms,
        )
        return {"tool_results": [result]}

    return execute_tool


def make_update_memory_node(
    memory: MemoryManager,
) -> Callable[[AgentState], Any]:
    """Persist the completed turn in memory after the final answer."""

    async def update_memory(state: AgentState) -> dict[str, Any]:
        query = state.get("query", "")
        answer = state.get("final_answer", "")

        if not answer:
            answer = state.get("current_thought", "No answer produced.")

        if query:
            await memory.store_interaction(Role.USER, query)
        if answer:
            await memory.store_interaction(
                Role.ASSISTANT,
                answer,
                metadata={
                    "steps": state.get("current_step", 0),
                    "tools_used": [
                        r.tool_name
                        for r in state.get("tool_results", [])
                        if r.success
                    ],
                },
            )

        stats = await memory.get_stats()
        logger.info("Memory updated: %s", stats)

        return {
            "messages": [
                Message(role=Role.USER, content=query),
                Message(role=Role.ASSISTANT, content=answer),
            ],
            "final_answer": answer,
            "metadata": {"memory_stats": stats},
        }

    return update_memory


# ── Conditional Edge ───────────────────────────────────────────


def make_should_continue(max_steps: int = 10) -> Callable[[AgentState], str]:
    """Return a routing function for the conditional edge after *reason*."""

    def should_continue(state: AgentState) -> str:
        if not state.get("should_continue", True):
            return "update_memory"
        if state.get("current_step", 0) >= max_steps:
            logger.warning("Max steps (%d) reached — forcing end", max_steps)
            return "update_memory"
        return "execute_tool"

    return should_continue
