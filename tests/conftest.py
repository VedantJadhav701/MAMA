"""
MAMA Test Configuration

Shared fixtures for unit and integration tests.
Provides a ``MockLLMProvider`` for GPU-free testing,
in-memory FAISS stores, and test settings.
"""
from __future__ import annotations

from typing import Any

import pytest

from mama.config.settings import MAMASettings
from mama.memory.faiss_store import FAISSMemoryStore
from mama.reasoning.base import LLMProvider
from mama.schemas import LLMResponse, MemoryEntry, MemoryType
from mama.tools.base import BaseTool, ToolExecutor, ToolRegistry


# ── Mock LLM Provider ────────────────────────────────────────


class MockLLMProvider(LLMProvider):
    """Deterministic provider for testing — no GPU, no network."""

    def __init__(self, responses: list[str] | None = None) -> None:
        self._responses = responses or ["This is a mock response."]
        self._call_count = 0

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        text = self._responses[self._call_count % len(self._responses)]
        self._call_count += 1
        return LLMResponse(
            content=text,
            model="mock-model",
            provider="mock",
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(text.split()),
            latency_ms=1.0,
        )

    def get_model_info(self) -> dict[str, Any]:
        return {"provider": "mock", "model": "mock-model"}

    async def health_check(self) -> bool:
        return True


# ── Echo Tool ─────────────────────────────────────────────────


class EchoTool(BaseTool):
    """Test tool that echoes its input."""

    @property
    def name(self) -> str:
        return "echo"

    @property
    def description(self) -> str:
        return "Echoes the input text."

    async def execute(self, **kwargs: Any) -> str:
        return f"Echo: {kwargs.get('text', '')}"


# ── Fixtures ──────────────────────────────────────────────────


@pytest.fixture
def test_settings() -> MAMASettings:
    """Settings tuned for fast, isolated testing."""
    return MAMASettings(
        ollama_base_url="http://localhost:11434",
        ollama_model="test-model",
        embedding_model="all-MiniLM-L6-v2",
        embedding_device="cpu",
        embedding_dimension=384,
        working_memory_capacity=5,
        max_react_steps=3,
        log_level="DEBUG",
        experiment_id="test",
        random_seed=42,
        enable_metrics=False,
    )


@pytest.fixture
def mock_llm() -> MockLLMProvider:
    return MockLLMProvider()


@pytest.fixture
def faiss_store() -> FAISSMemoryStore:
    """Fresh in-memory FAISS store per test."""
    return FAISSMemoryStore(dimension=384)


@pytest.fixture
def sample_memory_entry() -> MemoryEntry:
    """A sample entry with a dummy 384-dim embedding."""
    return MemoryEntry(
        content="The capital of France is Paris.",
        embedding=[0.1] * 384,
        memory_type=MemoryType.SEMANTIC,
        importance=0.8,
        metadata={"source": "test"},
    )


@pytest.fixture
def tool_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(EchoTool())
    return registry


@pytest.fixture
def tool_executor(tool_registry: ToolRegistry) -> ToolExecutor:
    return ToolExecutor(tool_registry)
