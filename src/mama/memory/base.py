"""
MAMA Memory Layer — Abstract Base Classes

Defines the contract for all memory implementations.

Titans-inspired three-tier architecture (simplified for Phase 1):
  - Working Memory: bounded deque, fast, holds current context
  - Episodic Memory: time-ordered interaction history with decay
  - Semantic Memory: vector-indexed long-term knowledge (FAISS)

The MemoryManager orchestrates encode → retrieve → consolidate → forget
across tiers.  Phase 2 will add learned surprise/forgetting gates;
Phase 1 uses rule-based promotion and exponential decay.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from mama.schemas import MemoryEntry, MemorySearchResult


class BaseMemoryStore(ABC):
    """Abstract base for a single memory tier (FAISS, TinyDB, etc.)."""

    @abstractmethod
    async def add(self, entry: MemoryEntry) -> str:
        """Store a memory entry.  Returns the entry ID."""
        ...

    @abstractmethod
    async def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[MemorySearchResult]:
        """Search memories by embedding similarity."""
        ...

    @abstractmethod
    async def get(self, entry_id: str) -> MemoryEntry | None:
        """Retrieve a specific memory by ID."""
        ...

    @abstractmethod
    async def delete(self, entry_id: str) -> bool:
        """Delete a memory entry.  Returns ``True`` if deleted."""
        ...

    @abstractmethod
    async def count(self) -> int:
        """Return the total number of stored memories."""
        ...

    @abstractmethod
    async def clear(self) -> None:
        """Remove all entries from this store."""
        ...

    @abstractmethod
    async def persist(self, path: str) -> None:
        """Persist the store to disk for session continuity."""
        ...

    @abstractmethod
    async def load(self, path: str) -> None:
        """Load a previously persisted store from disk."""
        ...


class BaseMemoryManager(ABC):
    """
    Orchestrates the three-tier memory system.

    Titans-inspired operations (rule-based in Phase 1):

    * **encode** — process new information into working memory.
    * **retrieve** — fetch relevant memories across all tiers.
    * **consolidate** — promote working → episodic → semantic
      when importance exceeds a threshold.
    * **forget** — apply exponential decay and prune stale entries.
    """

    @abstractmethod
    async def encode(
        self, content: str, metadata: dict[str, Any] | None = None,
    ) -> MemoryEntry:
        """Encode new information into working memory."""
        ...

    @abstractmethod
    async def retrieve(
        self, query: str, top_k: int = 5,
    ) -> list[MemorySearchResult]:
        """Retrieve relevant memories across all tiers."""
        ...

    @abstractmethod
    async def consolidate(self) -> int:
        """
        Promote memories between tiers.

        Returns the number of entries consolidated.
        """
        ...

    @abstractmethod
    async def forget(self) -> int:
        """
        Apply decay and remove memories below threshold.

        Returns the number of entries forgotten.
        """
        ...

    @abstractmethod
    async def get_working_context(self) -> list[MemoryEntry]:
        """Return current working-memory contents."""
        ...

    @abstractmethod
    async def get_stats(self) -> dict[str, Any]:
        """Return memory statistics for benchmarking reports."""
        ...
