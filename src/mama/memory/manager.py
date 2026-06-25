"""
MAMA Memory Manager

Orchestrates the three-tier Titans-inspired memory:
    Working  → current conversation (bounded deque)
    Episodic → important interactions (FAISS)
    Semantic → consolidated knowledge (FAISS)

Consolidation (Phase 1, rule-based):
    - Overflow from working memory is stored in episodic.
    - Episodic entries retrieved ≥ 3 times are promoted to semantic.
    - Decay tracking is present but pruning is deferred to Phase 2.
"""
from __future__ import annotations

import logging
from typing import Any, Callable

from mama.config.settings import MAMASettings
from mama.memory.base import BaseMemoryManager
from mama.memory.faiss_store import FAISSMemoryStore
from mama.memory.working_memory import WorkingMemory
from mama.schemas import (
    MemoryEntry,
    MemorySearchResult,
    MemoryType,
    Message,
    Role,
)

logger = logging.getLogger(__name__)


class MemoryManager(BaseMemoryManager):
    """
    Three-tier memory manager.

    Parameters
    ----------
    settings : MAMASettings
        Central configuration.
    embed_fn : Callable[[str], list[float]]
        A function that maps a string to an embedding vector.
        Injected so the manager has no dependency on any specific
        embedding library.
    """

    def __init__(
        self,
        settings: MAMASettings,
        embed_fn: Callable[[str], list[float]],
    ) -> None:
        self._settings = settings
        self._embed = embed_fn

        self.working = WorkingMemory(capacity=settings.working_memory_capacity)
        self.episodic = FAISSMemoryStore(dimension=settings.embedding_dimension)
        self.semantic = FAISSMemoryStore(dimension=settings.embedding_dimension)

    # ── Public API ─────────────────────────────────────────

    async def encode(
        self,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryEntry:
        embedding = self._embed(content)

        entry = MemoryEntry(
            content=content,
            embedding=embedding,
            memory_type=MemoryType.EPISODIC,
            importance=metadata.get("importance", 0.5) if metadata else 0.5,
            metadata=metadata or {},
        )

        msg = Message(
            role=Role.ASSISTANT,
            content=content,
            metadata={"memory_id": entry.id},
        )
        self.working.add(msg)
        await self.episodic.add(entry)

        logger.debug("Encoded memory %s: %.40s…", entry.id, content)
        return entry

    async def store_interaction(
        self,
        role: Role,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Store a user or assistant turn in working + episodic memory."""
        embedding = self._embed(content)

        entry = MemoryEntry(
            content=content,
            embedding=embedding,
            memory_type=MemoryType.EPISODIC,
            importance=0.6 if role == Role.USER else 0.4,
            metadata={"role": role.value, **(metadata or {})},
        )

        self.working.add(Message(role=role, content=content))
        await self.episodic.add(entry)

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[MemorySearchResult]:
        embedding = self._embed(query)

        ep = await self.episodic.search(embedding, top_k=top_k)
        sm = await self.semantic.search(embedding, top_k=top_k)

        # Merge, deduplicate, re-rank
        seen: set[str] = set()
        merged: list[MemorySearchResult] = []
        for r in sorted(ep + sm, key=lambda x: x.score, reverse=True):
            if r.entry.id not in seen:
                seen.add(r.entry.id)
                merged.append(r)

        for i, r in enumerate(merged[:top_k]):
            r.rank = i

        return merged[:top_k]

    async def consolidate(self) -> int:
        """Promote frequently-accessed episodic entries to semantic."""
        promoted = 0
        for entry in list(self.episodic._entries.values()):
            if entry.access_count >= 3:
                sem_entry = MemoryEntry(
                    content=entry.content,
                    embedding=entry.embedding,
                    memory_type=MemoryType.SEMANTIC,
                    importance=min(entry.importance + 0.1, 1.0),
                    access_count=entry.access_count,
                    metadata={**entry.metadata, "promoted_from": "episodic"},
                )
                await self.semantic.add(sem_entry)
                promoted += 1
        if promoted:
            logger.info("Consolidated %d entries → semantic", promoted)
        return promoted

    async def forget(self) -> int:
        # Phase 1: decay tracked in MemoryEntry.decay_factor but
        # not pruned.  Phase 2 adds learned forgetting.
        return 0

    async def get_working_context(self) -> list[MemoryEntry]:
        return [
            MemoryEntry(
                content=m.content,
                memory_type=MemoryType.WORKING,
                metadata={"role": m.role.value},
            )
            for m in self.working.get_all()
        ]

    async def get_stats(self) -> dict[str, Any]:
        return {
            "working_count": len(self.working),
            "working_capacity": self._settings.working_memory_capacity,
            "episodic_count": await self.episodic.count(),
            "semantic_count": await self.semantic.count(),
        }

    # ── Persistence ────────────────────────────────────────

    async def persist(self, base_path: str) -> None:
        await self.episodic.persist(f"{base_path}/episodic")
        await self.semantic.persist(f"{base_path}/semantic")

    async def load(self, base_path: str) -> None:
        await self.episodic.load(f"{base_path}/episodic")
        await self.semantic.load(f"{base_path}/semantic")


class WorkingOnlyMemoryManager(MemoryManager):
    """
    Memory manager with **only** working memory enabled.

    Episodic and semantic stores are present (inherited) but
    never written to or queried.  Useful as a minimal-memory
    ablation baseline in the benchmark matrix.
    """

    async def encode(
        self,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryEntry:
        embedding = self._embed(content)

        entry = MemoryEntry(
            content=content,
            embedding=embedding,
            memory_type=MemoryType.WORKING,
            importance=metadata.get("importance", 0.5) if metadata else 0.5,
            metadata=metadata or {},
        )

        msg = Message(
            role=Role.ASSISTANT,
            content=content,
            metadata={"memory_id": entry.id},
        )
        self.working.add(msg)

        logger.debug("WorkingOnly: encoded memory %s to working only", entry.id)
        return entry

    async def store_interaction(
        self,
        role: Role,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Store a turn in working memory only — episodic is skipped."""
        self.working.add(Message(role=role, content=content))

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[MemorySearchResult]:
        """No vector search — always returns an empty list."""
        return []

    async def consolidate(self) -> int:
        """No-op: nothing to consolidate without episodic/semantic."""
        return 0


class WorkingEpisodicMemoryManager(MemoryManager):
    """
    Memory manager with working + episodic memory enabled.

    Semantic memory (consolidation / promotion) is **disabled**.
    Retrieval searches episodic only.  Useful as the mid-tier
    ablation baseline in the benchmark matrix.
    """

    async def encode(
        self,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryEntry:
        embedding = self._embed(content)

        entry = MemoryEntry(
            content=content,
            embedding=embedding,
            memory_type=MemoryType.EPISODIC,
            importance=metadata.get("importance", 0.5) if metadata else 0.5,
            metadata=metadata or {},
        )

        msg = Message(
            role=Role.ASSISTANT,
            content=content,
            metadata={"memory_id": entry.id},
        )
        self.working.add(msg)
        await self.episodic.add(entry)

        logger.debug("WorkingEpisodic: encoded memory %s", entry.id)
        return entry

    async def store_interaction(
        self,
        role: Role,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Store a turn in working + episodic memory (no semantic)."""
        embedding = self._embed(content)

        entry = MemoryEntry(
            content=content,
            embedding=embedding,
            memory_type=MemoryType.EPISODIC,
            importance=0.6 if role == Role.USER else 0.4,
            metadata={"role": role.value, **(metadata or {})},
        )

        self.working.add(Message(role=role, content=content))
        await self.episodic.add(entry)

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[MemorySearchResult]:
        """Search episodic memory only — semantic is not queried."""
        embedding = self._embed(query)
        results = await self.episodic.search(embedding, top_k=top_k)

        for i, r in enumerate(results):
            r.rank = i

        return results

    async def consolidate(self) -> int:
        """No-op: semantic promotion is disabled."""
        return 0
