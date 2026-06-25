"""
Unit tests for the MAMA Tool Layer.
"""
from __future__ import annotations

from typing import Any
import pytest

from mama.tools.base import BaseTool, ToolParameter, ToolRegistry, ToolExecutor
from mama.exceptions import ToolError, ToolNotFoundError, ToolExecutionError
from mama.schemas import ToolCall


# ── Mock Tools for Testing ─────────────────────────────────────

class AddTool(BaseTool):
    @property
    def name(self) -> str:
        return "add"

    @property
    def description(self) -> str:
        return "Adds two numbers."

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(name="a", type="integer", description="First number"),
            ToolParameter(name="b", type="integer", description="Second number"),
        ]

    async def execute(self, **kwargs: Any) -> str:
        # Intentionally raise errors if types are wrong
        try:
            a = int(kwargs["a"])
            b = int(kwargs["b"])
            return str(a + b)
        except (KeyError, ValueError) as e:
            raise ToolExecutionError(f"Invalid inputs: {e}")


# ── Tests ──────────────────────────────────────────────────────

def test_tool_specification():
    tool = AddTool()
    spec = tool.get_spec()
    assert spec.name == "add"
    assert spec.description == "Adds two numbers."
    assert len(spec.parameters) == 2
    assert spec.parameters[0].name == "a"
    assert spec.parameters[0].type == "integer"


def test_tool_registry():
    registry = ToolRegistry()
    assert len(registry.tool_names) == 0

    tool = AddTool()
    registry.register(tool)
    assert len(registry.tool_names) == 1
    assert registry.tool_names[0] == "add"
    assert registry.has("add")
    assert registry.get("add") == tool

    # Registered specs list
    specs = registry.list_specs()
    assert len(specs) == 1
    assert specs[0].name == "add"


@pytest.mark.asyncio
async def test_tool_executor_success(tool_executor):
    # Using the fixture EchoTool registered as "echo" in conftest.py
    call = ToolCall(tool_name="echo", arguments={"text": "hello"})
    result = await tool_executor.execute(call)
    assert result.success is True
    assert result.output == "Echo: hello"
    assert result.tool_name == "echo"


@pytest.mark.asyncio
async def test_tool_executor_not_found(tool_executor):
    call = ToolCall(tool_name="non_existent", arguments={})
    with pytest.raises(ToolNotFoundError):
        await tool_executor.execute(call)


@pytest.mark.asyncio
async def test_tool_executor_validation_error():
    registry = ToolRegistry()
    registry.register(AddTool())
    executor = ToolExecutor(registry)

    # Missing arguments will raise a KeyError during AddTool.execute and be caught in execute
    call = ToolCall(tool_name="add", arguments={"a": 5})
    result = await executor.execute(call)
    assert result.success is False
    assert "Invalid inputs" in result.error
    assert result.tool_name == "add"
