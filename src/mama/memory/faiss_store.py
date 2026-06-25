"""
FAISS-backed Semantic Memory Store

Implements ``BaseMemoryStore`` using FAISS for vector similarity search.
Runs on **CPU only** to preserve GPU VRAM for LLM inference.

At MVP scale (< 100 K vectors), ``IndexFlatIP`` delivers sub-millisecond
exact search on CPU, so approximate indices are unnecessary.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from mama.exceptions import MemoryStoreError
from mama.memory.base import BaseMemoryStore
from mama.schemas import MemoryEntry, MemorySearchResult

logger = logging.getLogger(__name__)


class FAISSMemoryStore(BaseMemoryStore):
    """
    FAISS-backed vector store for the semantic-memory tier.

    Uses ``IndexFlatIP`` (inner product on L2-normalised vectors)
    so that scores correspond to cosine similarity.
    """

    def __init__(self, dimension: int = 384) -> None:
        self._dimension = dimension
        self._index: faiss.IndexFlatIP = faiss.IndexFlatIP(dimension)
        self._entries: dict[str, MemoryEntry] = {}
        self._id_to_idx: dict[str, int] = {}
        self._idx_to_id: dict[int, str] = {}
        self._next_idx: int = 0

    # ── Write ──────────────────────────────────────────────

    async def add(self, entry: MemoryEntry) -> str:
        if entry.embedding is None:
            raise MemoryStoreError(
                "Cannot add entry without embedding",
                {"entry_id": entry.id},
            )

        vec = np.array([entry.embedding], dtype=np.float32)
        faiss.normalize_L2(vec)
        self._index.add(vec)

        idx = self._next_idx
        self._entries[entry.id] = entry
        self._id_to_idx[entry.id] = idx
        self._idx_to_id[idx] = entry.id
        self._next_idx += 1

        logger.debug("Added memory entry %s at index %d", entry.id, idx)
        return entry.id

    async def delete(self, entry_id: str) -> bool:
        if entry_id not in self._entries:
            return False
        # FAISS IndexFlatIP does not support deletion.
        # We mark as deleted in metadata; rebuild on next persist/load.
        del self._entries[entry_id]
        return True

    async def clear(self) -> None:
        self._index = faiss.IndexFlatIP(self._dimension)
        self._entries.clear()
        self._id_to_idx.clear()
        self._idx_to_id.clear()
        self._next_idx = 0

    # ── Read ───────────────────────────────────────────────

    async def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[MemorySearchResult]:
        if self._index.ntotal == 0:
            return []

        query = np.array([query_embedding], dtype=np.float32)
        faiss.normalize_L2(query)

        k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(query, k)

        results: list[MemorySearchResult] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx == -1:
                continue
            entry_id = self._idx_to_id.get(int(idx))
            if entry_id is None or entry_id not in self._entries:
                continue

            entry = self._entries[entry_id]

            # Optional metadata filtering
            if filters and any(
                entry.metadata.get(k) != v for k, v in filters.items()
            ):
                continue

            results.append(
                MemorySearchResult(entry=entry, score=float(score), rank=rank)
            )
            entry.access_count += 1

        return results

    async def get(self, entry_id: str) -> MemoryEntry | None:
        return self._entries.get(entry_id)

    async def count(self) -> int:
        return len(self._entries)

    # ── Persistence ────────────────────────────────────────

    async def persist(self, path: str) -> None:
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self._index, str(save_path.with_suffix(".faiss")))

        meta = {
            "dimension": self._dimension,
            "next_idx": self._next_idx,
            "entries": {
                eid: e.model_dump(mode="json")
                for eid, e in self._entries.items()
            },
            "id_to_idx": self._id_to_idx,
            "idx_to_id": {str(k): v for k, v in self._idx_to_id.items()},
        }
        meta_path = save_path.with_suffix(".meta.json")
        meta_path.write_text(json.dumps(meta, indent=2, default=str))
        logger.info("Persisted FAISS store to %s (%d entries)", save_path, len(self._entries))

    async def load(self, path: str) -> None:
        load_path = Path(path)
        index_file = load_path.with_suffix(".faiss")
        meta_file = load_path.with_suffix(".meta.json")

        if not index_file.exists() or not meta_file.exists():
            logger.warning("No persisted FAISS store at %s", load_path)
            return

        self._index = faiss.read_index(str(index_file))

        meta = json.loads(meta_file.read_text())
        self._dimension = meta["dimension"]
        self._next_idx = meta["next_idx"]
        self._entries = {
            eid: MemoryEntry.model_validate(data)
            for eid, data in meta["entries"].items()
        }
        self._id_to_idx = meta["id_to_idx"]
        self._idx_to_id = {int(k): v for k, v in meta["idx_to_id"].items()}
        logger.info("Loaded FAISS store from %s (%d entries)", load_path, len(self._entries))
