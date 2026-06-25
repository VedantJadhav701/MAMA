"""
Unit tests for the MAMA Reasoning Layer (ReActAgent).
"""
from __future__ import annotations

import pytest

from tests.conftest import MockLLMProvider
from mama.agents.react_agent import ReActAgent
from mama.exceptions import MaxStepsExceededError
from mama.schemas import ReActStep, ToolCall, AgentAction


@pytest.mark.asyncio
async def test_react_agent_final_answer(tool_registry):
    # Mock LLM that goes straight to final answer
    llm = MockLLMProvider(responses=[
        "Thought: I can answer this directly.\nFinal Answer: The answer is 42."
    ])
    agent = ReActAgent(llm=llm, tools=tool_registry, max_steps=3)

    action, response = await agent.step(
        query="What is the answer?",
        memory_context=[],
        step_history=[],
        tool_observations=[],
    )

    assert action.is_final is True
    assert action.answer == "The answer is 42."
    assert action.thought == "I can answer this directly."
    assert response.completion_tokens > 0


@pytest.mark.asyncio
async def test_react_agent_tool_use(tool_registry):
    # Mock LLM that requests a tool
    llm = MockLLMProvider(responses=[
        'Thought: I need to echo the greeting.\nAction: echo\nAction Input: {"text": "hello"}',
        'Thought: I got the echo. Now I can finish.\nFinal Answer: Hello!'
    ])
    agent = ReActAgent(llm=llm, tools=tool_registry, max_steps=3)

    # Step 1: Tool requested
    action, response = await agent.step(
        query="Say hello",
        memory_context=[],
        step_history=[],
        tool_observations=[],
    )

    assert action.is_final is False
    assert action.action is not None
    assert action.action.tool_name == "echo"
    assert action.action.arguments == {"text": "hello"}
    assert action.thought == "I need to echo the greeting."

    # Simulate tool execution and add to history
    history = [ReActStep(step_number=1, thought=action.thought, action=action.action)]
    observations = ["Echo: hello"]

    # Step 2: Final answer
    action2, response2 = await agent.step(
        query="Say hello",
        memory_context=[],
        step_history=history,
        tool_observations=observations,
    )

    assert action2.is_final is True
    assert action2.answer == "Hello!"
    assert action2.thought == "I got the echo. Now I can finish."


@pytest.mark.asyncio
async def test_react_agent_max_steps(tool_registry):
    llm = MockLLMProvider(responses=["Thought: looping...\nAction: echo\nAction Input: {}"])
    agent = ReActAgent(llm=llm, tools=tool_registry, max_steps=2)

    # 2 steps already in history
    history = [
        ReActStep(step_number=1, thought="1", action=ToolCall(tool_name="echo", arguments={})),
        ReActStep(step_number=2, thought="2", action=ToolCall(tool_name="echo", arguments={})),
    ]

    with pytest.raises(MaxStepsExceededError):
        await agent.step(
            query="Loop",
            memory_context=[],
            step_history=history,
            tool_observations=["obs1", "obs2"],
        )


def test_react_agent_parse_fallback(tool_registry):
    llm = MockLLMProvider()
    agent = ReActAgent(llm=llm, tools=tool_registry)

    # Test parser with messy text (no formal Thought/Action)
    action = agent._parse_response("This is just direct text without any thought prefix.")
    assert action.is_final is True
    assert action.answer == "This is just direct text without any thought prefix."
    assert action.thought == "This is just direct text without any thought prefix."


def test_react_agent_parse_unknown_tool(tool_registry):
    llm = MockLLMProvider()
    agent = ReActAgent(llm=llm, tools=tool_registry)

    # Text requesting a tool not in registry
    action = agent._parse_response("Thought: calling magic...\nAction: magic_wand\nAction Input: {}")
    assert action.is_final is True
    assert "magic_wand" in action.answer
    assert "not available" in action.answer
