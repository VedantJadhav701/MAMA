"""
MAMA ReAct Agent

Implements the Thought → Action → Observation loop.
Stateless: given a query, memory context, and step history,
produces the next AgentAction (tool call or final answer).
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from mama.exceptions import MaxStepsExceededError
from mama.reasoning.base import LLMProvider
from mama.schemas import AgentAction, LLMResponse, ReActStep, ToolCall
from mama.tools.base import ToolRegistry

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are MAMA, a Memory-Augmented reasoning agent. You solve tasks step \
by step, using tools when needed.

You MUST respond in EXACTLY one of these two formats:

FORMAT A — when you need to use a tool:
Thought: <your reasoning>
Action: <tool_name>
Action Input: <JSON object with tool arguments>

FORMAT B — when you have the final answer:
Thought: <your reasoning>
Final Answer: <your complete answer>

RULES:
- Always begin with "Thought:".
- Use at most one Action per response.
- Action Input MUST be valid JSON (use double quotes).
- When memory context is provided, incorporate it into your reasoning.
- If no tool is needed, go straight to Final Answer.
"""


class ReActAgent:
    """
    Stateless ReAct agent.

    Call :meth:`step` repeatedly until ``AgentAction.is_final`` is True.
    """

    def __init__(
        self,
        llm: LLMProvider,
        tools: ToolRegistry,
        max_steps: int = 10,
    ) -> None:
        self._llm = llm
        self._tools = tools
        self._max_steps = max_steps

    async def step(
        self,
        query: str,
        memory_context: list[str],
        step_history: list[ReActStep],
        tool_observations: list[str],
    ) -> tuple[AgentAction, LLMResponse]:
        """
        Run one ReAct iteration.

        Returns ``(action, llm_response)`` so callers can track tokens.
        """
        if len(step_history) >= self._max_steps:
            raise MaxStepsExceededError(
                f"Exceeded {self._max_steps} ReAct steps",
                {"query": query, "steps": len(step_history)},
            )

        prompt = self._build_prompt(
            query, memory_context, step_history, tool_observations,
        )
        response = await self._llm.generate(
            prompt,
            system_prompt=SYSTEM_PROMPT,
            stop=["Observation:"],
        )

        content = response.content.strip()
        if not content.startswith("Thought:"):
            content = "Thought: " + content

        action = self._parse_response(content)
        return action, response

    # ── Prompt Construction ────────────────────────────────

    def _build_prompt(
        self,
        query: str,
        memory_context: list[str],
        history: list[ReActStep],
        observations: list[str],
    ) -> str:
        parts: list[str] = []

        # Tool catalogue
        specs = self._tools.list_specs()
        if specs:
            parts.append("Available tools:")
            for s in specs:
                params = ", ".join(f"{p.name}: {p.type}" for p in s.parameters)
                parts.append(f"  - {s.name}({params}): {s.description}")
            parts.append("")

        # Memory context
        if memory_context:
            parts.append("Relevant memory from prior interactions:")
            for i, mem in enumerate(memory_context, 1):
                parts.append(f"  [{i}] {mem}")
            parts.append("")

        parts.append(f"User question: {query}")
        parts.append("")

        # Replay previous Thought/Action/Observation triples
        if history:
            parts.append("Reasoning steps so far:")
            obs_idx = 0
            for step in history:
                parts.append(f"Thought: {step.thought}")
                if step.action:
                    parts.append(f"Action: {step.action.tool_name}")
                    parts.append(
                        f"Action Input: {json.dumps(step.action.arguments)}"
                    )
                    if obs_idx < len(observations):
                        parts.append(f"Observation: {observations[obs_idx]}")
                        obs_idx += 1
            parts.append("")

        parts.append("Thought:")
        return "\n".join(parts)

    # ── Response Parsing ───────────────────────────────────

    def _parse_response(self, text: str) -> AgentAction:
        text = text.strip()

        # -- Thought --
        thought_match = re.search(
            r"Thought:\s*(.+?)(?=\n(?:Action:|Final Answer:)|$)",
            text,
            re.DOTALL,
        )
        thought = (
            thought_match.group(1).strip()
            if thought_match
            else text.split("\n")[0].strip()
        )

        # -- Final Answer --
        final_match = re.search(r"Final Answer:\s*(.+)", text, re.DOTALL)
        if final_match:
            return AgentAction(
                thought=thought,
                is_final=True,
                answer=final_match.group(1).strip(),
            )

        # -- Action + Action Input --
        action_match = re.search(r"Action:\s*(.+?)(?:\n|$)", text)
        if action_match:
            tool_name = action_match.group(1).strip()

            input_match = re.search(
                r"Action Input:\s*(.+?)(?:\nObservation:|$)",
                text,
                re.DOTALL,
            )
            arguments: dict[str, Any] = {}
            if input_match:
                raw = input_match.group(1).strip()
                try:
                    arguments = json.loads(raw)
                except json.JSONDecodeError:
                    arguments = {"input": raw}

            if not self._tools.has(tool_name):
                logger.warning("Unknown tool requested: %s", tool_name)
                return AgentAction(
                    thought=thought,
                    is_final=True,
                    answer=(
                        f"I tried to use tool '{tool_name}' but it is not "
                        f"available. Available tools: {self._tools.tool_names}"
                    ),
                )

            return AgentAction(
                thought=thought,
                action=ToolCall(tool_name=tool_name, arguments=arguments),
            )

        # Fallback: treat entire output as the final answer
        return AgentAction(thought=thought, is_final=True, answer=thought)
