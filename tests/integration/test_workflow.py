"""
Integration tests for the MAMA LangGraph workflow.
"""
from __future__ import annotations

import pytest

from tests.conftest import MockLLMProvider
from mama.config.settings import MAMASettings
from mama.memory.manager import MemoryManager
from mama.tools.base import ToolRegistry
from mama.graph.workflow import build_workflow


@pytest.mark.asyncio
async def test_end_to_end_react_workflow(test_settings, tool_registry):
    # Setup mock LLM that calls 'echo' tool then gives final answer
    llm = MockLLMProvider(responses=[
        'Thought: I need to call echo.\nAction: echo\nAction Input: {"text": "workflow test"}',
        'Thought: Echo returned success. I can now conclude.\nFinal Answer: Workflow verified.'
    ])

    # Setup memory manager with dummy embedder
    def dummy_embed(text: str) -> list[float]:
        return [0.1] * 384
    memory = MemoryManager(settings=test_settings, embed_fn=dummy_embed)

    # Build the compiled workflow
    workflow = build_workflow(
        memory=memory,
        llm=llm,
        tools=tool_registry,
        max_steps=test_settings.max_react_steps,
    )

    # Invoke
    result = await workflow.ainvoke(
        {
            "query": "Verify the workflow.",
            "messages": [],
            "react_steps": [],
            "tool_results": [],
            "current_step": 0,
            "should_continue": True,
            "total_llm_calls": 0,
            "total_tokens": 0,
            "metadata": {},
        }
    )

    # Assertions on ending state
    assert result["final_answer"] == "Workflow verified."
    assert result["current_step"] == 2
    assert len(result["react_steps"]) == 2
    assert result["react_steps"][0].thought == "I need to call echo."
    assert result["react_steps"][0].action.tool_name == "echo"
    assert result["react_steps"][1].thought == "Echo returned success. I can now conclude."

    assert len(result["tool_results"]) == 1
    assert result["tool_results"][0].tool_name == "echo"
    assert result["tool_results"][0].output == "Echo: workflow test"
    assert result["tool_results"][0].success is True

    # Assertions on memory update
    stats = await memory.get_stats()
    assert stats["working_count"] == 2  # user input + assistant final answer
    assert stats["episodic_count"] == 2
