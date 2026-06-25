"""
MAMA Tool System — Base Classes, Registry, and Executor

Tools are the agent's interface to the environment.  Every tool:
  1. Declares a ``ToolSpec`` (name, description, parameters) for prompt injection.
  2. Implements ``execute(**kwargs) -> str`` for action dispatch.
  3. Returns timing via ``ToolResult`` for latency benchmarking.

Register tools at startup::

    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(SearchTool())

    executor = ToolExecutor(registry)
    result = await executor.execute(ToolCall(tool_name="calculator", arguments={"expr": "2+2"}))
"""
from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from mama.exceptions import ToolExecutionError, ToolNotFoundError
from mama.schemas import ToolCall, ToolResult

logger = logging.getLogger(__name__)


# ── Specifications ─────────────────────────────────────────────


class ToolParameter(BaseModel):
    """Schema for a single tool parameter."""

    name: str
    type: str = "string"
    description: str = ""
    required: bool = True
    default: Any = None


class ToolSpec(BaseModel):
    """
    Tool specification injected into the LLM prompt.

    Contains everything the model needs to decide when and how to
    call a tool.
    """

    name: str
    description: str
    parameters: list[ToolParameter] = Field(default_factory=list)


# ── Abstract Tool ──────────────────────────────────────────────


class BaseTool(ABC):
    """Abstract base class for all MAMA tools."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique tool identifier."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description for the LLM."""
        ...

    @property
    def parameters(self) -> list[ToolParameter]:
        """Override to declare parameters."""
        return []

    @abstractmethod
    async def execute(self, **kwargs: Any) -> str:
        """Execute the tool.  Return result as a string."""
        ...

    def get_spec(self) -> ToolSpec:
        """Build the ``ToolSpec`` for prompt injection."""
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=self.parameters,
        )


# ── Registry ───────────────────────────────────────────────────


class ToolRegistry:
    """Thread-safe registry of available tools."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        if tool.name in self._tools:
            logger.warning("Overwriting tool registration: %s", tool.name)
        self._tools[tool.name] = tool
        logger.info("Registered tool: %s", tool.name)

    def get(self, name: str) -> BaseTool:
        if name not in self._tools:
            raise ToolNotFoundError(
                f"Tool '{name}' not found",
                {"available": list(self._tools.keys())},
            )
        return self._tools[name]

    def list_specs(self) -> list[ToolSpec]:
        return [t.get_spec() for t in self._tools.values()]

    def has(self, name: str) -> bool:
        return name in self._tools

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools.keys())


# ── Executor ───────────────────────────────────────────────────


class ToolExecutor:
    """Dispatches ``ToolCall`` to the registry with timing & error handling."""

    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry

    async def execute(self, call: ToolCall) -> ToolResult:
        start = time.perf_counter()
        try:
            tool = self._registry.get(call.tool_name)
            output = await tool.execute(**call.arguments)
            elapsed = (time.perf_counter() - start) * 1000

            logger.info(
                "Tool executed: %s (%.1f ms)",
                call.tool_name,
                elapsed,
            )
            return ToolResult(
                tool_name=call.tool_name,
                output=output,
                success=True,
                execution_time_ms=elapsed,
            )

        except ToolNotFoundError:
            raise

        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1000
            logger.error("Tool %s failed: %s", call.tool_name, exc)
            return ToolResult(
                tool_name=call.tool_name,
                output="",
                success=False,
                error=str(exc),
                execution_time_ms=elapsed,
            )
