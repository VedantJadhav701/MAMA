"""
Ollama LLM Provider

Implements ``LLMProvider`` for local Ollama inference.
Designed for RTX 3050 4 GB VRAM with quantised models
(``qwen2.5:3b``, ``phi3:mini``, ``mistral:7b-q4``).
"""
from __future__ import annotations

import logging
import time
from typing import Any, AsyncIterator

import ollama as ollama_client

from mama.config.settings import MAMASettings
from mama.exceptions import LLMConnectionError, LLMError
from mama.reasoning.base import LLMProvider
from mama.schemas import LLMResponse

logger = logging.getLogger(__name__)


class OllamaProvider(LLMProvider):
    """
    Ollama-backed LLM provider.

    Connects to a local Ollama server.  Supports both batch and
    streaming generation.  Token counts and latency are captured
    in every ``LLMResponse`` for benchmarking.
    """

    def __init__(self, settings: MAMASettings | None = None) -> None:
        self._settings = settings or MAMASettings()
        self._client = ollama_client.AsyncClient(
            host=self._settings.ollama_base_url,
        )
        self._model = self._settings.ollama_model

    # ── Generation ─────────────────────────────────────────

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        temp = temperature if temperature is not None else self._settings.llm_temperature
        max_tok = max_tokens if max_tokens is not None else self._settings.llm_max_tokens

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        start = time.perf_counter()
        try:
            resp = await self._client.chat(
                model=self._model,
                messages=messages,
                options={
                    "temperature": temp,
                    "num_predict": max_tok,
                    "num_ctx": 2048,
                    "stop": stop or [],
                },
            )
        except Exception as exc:
            msg = str(exc)
            if "connect" in msg.lower() or "refused" in msg.lower():
                raise LLMConnectionError(
                    f"Cannot reach Ollama at {self._settings.ollama_base_url}",
                    {"url": self._settings.ollama_base_url, "model": self._model},
                ) from exc
            raise LLMError(f"Ollama generation failed: {msg}") from exc

        elapsed_ms = (time.perf_counter() - start) * 1000

        return LLMResponse(
            content=resp["message"]["content"],
            model=self._model,
            provider="ollama",
            prompt_tokens=resp.get("prompt_eval_count", 0),
            completion_tokens=resp.get("eval_count", 0),
            latency_ms=elapsed_ms,
            metadata={
                "total_duration_ns": resp.get("total_duration", 0),
                "load_duration_ns": resp.get("load_duration", 0),
            },
        )

    # ── Streaming ──────────────────────────────────────────

    async def stream(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        temp = temperature if temperature is not None else self._settings.llm_temperature
        max_tok = max_tokens if max_tokens is not None else self._settings.llm_max_tokens

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            stream = await self._client.chat(
                model=self._model,
                messages=messages,
                stream=True,
                options={
                    "temperature": temp,
                    "num_predict": max_tok,
                    "num_ctx": 2048,
                    "stop": stop or [],
                },
            )
            async for chunk in stream:
                token = chunk["message"]["content"]
                if token:
                    yield token
        except Exception as exc:
            raise LLMError(f"Ollama streaming failed: {exc}") from exc

    # ── Metadata ───────────────────────────────────────────

    def get_model_info(self) -> dict[str, Any]:
        return {
            "provider": "ollama",
            "model": self._model,
            "base_url": self._settings.ollama_base_url,
            "temperature": self._settings.llm_temperature,
            "max_tokens": self._settings.llm_max_tokens,
        }

    async def health_check(self) -> bool:
        try:
            response = await self._client.list()
            available: list[str] = []
            # Handle ListResponse object from newer ollama SDK
            if hasattr(response, "models"):
                available = [m.model for m in response.models if hasattr(m, "model")]
            # Handle dict-like format as fallback
            elif isinstance(response, dict) and "models" in response:
                available = [
                    m.get("model") or m.get("name")
                    for m in response["models"]
                    if isinstance(m, dict)
                ]
            else:
                # If it's a list itself
                for m in response:
                    if hasattr(m, "model"):
                        available.append(m.model)
                    elif isinstance(m, dict):
                        available.append(m.get("model") or m.get("name"))

            return self._model in available or any(
                self._model in name for name in available if name
            )
        except Exception as e:
            logger.error("Ollama health check failed: %s", e)
            return False
