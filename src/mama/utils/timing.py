"""
MAMA Timing Utilities

Decorators and context managers for measuring execution time.
Essential for latency tables in the research paper.

Usage::

    # Context manager
    with timed("faiss_search"):
        results = await store.search(query, top_k=5)

    # Async decorator
    @timed_async("llm_generate")
    async def generate(prompt: str) -> str: ...

    # Export for paper tables
    stats = get_all_stats()
    # {"faiss_search": {"count": 42, "mean_ms": 0.3, "p95_ms": 0.7, ...}}
"""
from __future__ import annotations

import functools
import logging
import time
from contextlib import contextmanager
from typing import Any, Callable

logger = logging.getLogger(__name__)


class TimingStats:
    """Accumulates timing measurements for a named operation."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._measurements: list[float] = []

    def record(self, elapsed_ms: float) -> None:
        self._measurements.append(elapsed_ms)

    @property
    def count(self) -> int:
        return len(self._measurements)

    @property
    def total_ms(self) -> float:
        return sum(self._measurements)

    @property
    def mean_ms(self) -> float:
        return self.total_ms / self.count if self.count else 0.0

    @property
    def min_ms(self) -> float:
        return min(self._measurements) if self._measurements else 0.0

    @property
    def max_ms(self) -> float:
        return max(self._measurements) if self._measurements else 0.0

    def _percentile(self, p: float) -> float:
        if not self._measurements:
            return 0.0
        s = sorted(self._measurements)
        idx = min(int(len(s) * p / 100), len(s) - 1)
        return s[idx]

    @property
    def p50_ms(self) -> float:
        return self._percentile(50)

    @property
    def p95_ms(self) -> float:
        return self._percentile(95)

    @property
    def p99_ms(self) -> float:
        return self._percentile(99)

    def to_dict(self) -> dict[str, Any]:
        """Export for experiment logging and paper tables."""
        return {
            "name": self.name,
            "count": self.count,
            "total_ms": round(self.total_ms, 2),
            "mean_ms": round(self.mean_ms, 2),
            "min_ms": round(self.min_ms, 2),
            "max_ms": round(self.max_ms, 2),
            "p50_ms": round(self.p50_ms, 2),
            "p95_ms": round(self.p95_ms, 2),
            "p99_ms": round(self.p99_ms, 2),
        }


# ── Global Registry ───────────────────────────────────────────

_registry: dict[str, TimingStats] = {}


def get_stats(name: str) -> TimingStats:
    """Get or create a ``TimingStats`` instance."""
    if name not in _registry:
        _registry[name] = TimingStats(name)
    return _registry[name]


def get_all_stats() -> dict[str, dict[str, Any]]:
    """Export all stats — call this at the end of a benchmark run."""
    return {name: s.to_dict() for name, s in _registry.items()}


def reset_stats() -> None:
    """Reset all stats.  Call between benchmark runs."""
    _registry.clear()


# ── Context Manager ────────────────────────────────────────────


@contextmanager
def timed(name: str):
    """Time a block of code and record to the global registry."""
    start = time.perf_counter()
    yield
    elapsed = (time.perf_counter() - start) * 1000
    get_stats(name).record(elapsed)
    logger.debug("timed %s: %.2f ms", name, elapsed)


# ── Decorator ──────────────────────────────────────────────────


def timed_async(name: str | None = None) -> Callable:
    """Async decorator that records execution time."""

    def decorator(func: Callable) -> Callable:
        op_name = name or f"{func.__module__}.{func.__qualname__}"

        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            result = await func(*args, **kwargs)
            elapsed = (time.perf_counter() - start) * 1000
            get_stats(op_name).record(elapsed)
            return result

        return wrapper

    return decorator
