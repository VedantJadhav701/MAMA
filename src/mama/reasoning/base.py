"""
MAMA Reasoning Layer — Pluggable LLM Provider Interface

This abstraction is the key enabler for ablation studies:

* Swap ``OllamaProvider`` for ``MockProvider`` to benchmark without GPU.
* Plug in ``HuggingFaceProvider`` to compare Mamba-SSM vs. transformer.
* Every provider returns ``LLMResponse`` with standardised token counts
  and latency so benchmarks are provider-agnostic.

Implement a new provider by subclassing ``LLMProvider`` and registering
it via ``ProviderRegistry``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator

from mama.schemas import LLMResponse


class LLMProvider(ABC):
    """
    Abstract base class for language-model providers.

    Subclass contract:
        - ``generate()`` — required
        - ``stream()``   — optional (raises ``NotImplementedError`` by default)
        - ``get_model_info()`` — required (for experiment logging)
        - ``health_check()``   — required (for startup validation)
    """

    @abstractmethod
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
        """Generate a single completion."""
        ...

    async def stream(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream tokens.  Override if the backend supports it."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support streaming"
        )
        # unreachable yield keeps the type checker happy
        yield ""  # pragma: no cover

    @abstractmethod
    def get_model_info(self) -> dict[str, Any]:
        """Return model metadata for experiment logging."""
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        """Return ``True`` if the provider is reachable and ready."""
        ...


class ProviderRegistry:
    """
    Registry of available LLM providers.

    Usage::

        registry = ProviderRegistry()
        registry.register("ollama", OllamaProvider(settings))
        registry.register("mock", MockProvider(["hello"]))

        provider = registry.get("ollama")
    """

    def __init__(self) -> None:
        self._providers: dict[str, LLMProvider] = {}

    def register(self, name: str, provider: LLMProvider) -> None:
        self._providers[name] = provider

    def get(self, name: str) -> LLMProvider:
        if name not in self._providers:
            raise KeyError(
                f"Provider '{name}' not registered.  "
                f"Available: {list(self._providers)}"
            )
        return self._providers[name]

    def list_providers(self) -> list[str]:
        return list(self._providers.keys())
