"""
Unit tests for the MAMA Memory Layer.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
import pytest

from mama.config.settings import MAMASettings
from mama.memory.working_memory import WorkingMemory
from mama.memory.faiss_store import FAISSMemoryStore
from mama.memory.manager import MemoryManager
from mama.schemas import Message, Role, MemoryEntry, MemoryType, MemorySearchResult
from mama.exceptions import MemoryStoreError

# ── Working Memory Tests ───────────────────────────────────────

def test_working_memory_capacity():
    wm = WorkingMemory(capacity=3)
    assert len(wm) == 0
    assert not wm.is_full

    m1 = Message(role=Role.USER, content="Hello")
    m2 = Message(role=Role.ASSISTANT, content="Hi")
    m3 = Message(role=Role.USER, content="How are you?")

    # Add within capacity
    assert wm.add(m1) is None
    assert wm.add(m2) is None
    assert wm.add(m3) is None
    assert len(wm) == 3
    assert wm.is_full

    # Eviction on overflow
    m4 = Message(role=Role.ASSISTANT, content="I'm good")
    evicted = wm.add(m4)
    assert evicted == m1
    assert len(wm) == 3
    assert wm.get_all() == [m2, m3, m4]

    # Check overflow collection
    overflow = wm.drain_overflow()
    assert overflow == [m1]
    assert wm.drain_overflow() == []

    # Get recent
    assert wm.get_recent(2) == [m3, m4]
    assert wm.get_recent(5) == [m2, m3, m4]

    # Clear
    wm.clear()
    assert len(wm) == 0
    assert wm.drain_overflow() == []


# ── FAISS Memory Store Tests ───────────────────────────────────

@pytest.mark.asyncio
async def test_faiss_store_lifecycle(faiss_store, sample_memory_entry):
    store = faiss_store
    assert await store.count() == 0

    # Ensure embeddings are distinct to avoid FAISS returning them in arbitrary order due to L2 normalization
    sample_memory_entry.embedding = [1.0] + [0.0] * 383
    # Add entry
    eid = await store.add(sample_memory_entry)
    assert eid == sample_memory_entry.id
    assert await store.count() == 1

    # Get entry
    retrieved = await store.get(eid)
    assert retrieved == sample_memory_entry

    # Add another entry
    entry2 = MemoryEntry(
        content="The capital of Germany is Berlin.",
        embedding=[0.0, 1.0] + [0.0] * 382,
        memory_type=MemoryType.SEMANTIC,
        importance=0.9,
    )
    await store.add(entry2)
    assert await store.count() == 2

    # Query search
    results = await store.search([1.0] + [0.0] * 383, top_k=2)
    assert len(results) == 2
    assert results[0].entry.id == sample_memory_entry.id
    assert results[0].entry.access_count == 1

    # Metadata filtering
    results_filtered = await store.search([1.0] + [0.0] * 383, top_k=2, filters={"source": "test"})
    assert len(results_filtered) == 1
    assert results_filtered[0].entry.id == sample_memory_entry.id

    # Delete entry
    deleted = await store.delete(eid)
    assert deleted is True
    assert await store.count() == 1
    assert await store.get(eid) is None

    # Clear store
    await store.clear()
    assert await store.count() == 0


@pytest.mark.asyncio
async def test_faiss_store_persistence(sample_memory_entry):
    store = FAISSMemoryStore(dimension=384)
    await store.add(sample_memory_entry)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = str(Path(tmpdir) / "test_index")
        await store.persist(path)

        # Load into a new store
        new_store = FAISSMemoryStore(dimension=384)
        await new_store.load(path)

        assert await new_store.count() == 1
        retrieved = await new_store.get(sample_memory_entry.id)
        assert retrieved.content == sample_memory_entry.content
        assert retrieved.importance == sample_memory_entry.importance


@pytest.mark.asyncio
async def test_faiss_store_invalid_entry():
    store = FAISSMemoryStore(dimension=384)
    entry = MemoryEntry(
        content="No embedding.",
        embedding=None,
        memory_type=MemoryType.EPISODIC,
    )
    with pytest.raises(MemoryStoreError):
        await store.add(entry)


# ── Memory Manager Tests ───────────────────────────────────────

@pytest.mark.asyncio
async def test_memory_manager_integration(test_settings):
    # Dummy embed function that yields deterministic mock embeddings
    def dummy_embed(text: str) -> list[float]:
        # Distinct embeddings for different queries/texts
        return [1.0] + [0.0] * 383 if "Paris" in text else [0.0, 1.0] + [0.0] * 382

    manager = MemoryManager(settings=test_settings, embed_fn=dummy_embed)

    # Encode assistant memory
    entry1 = await manager.encode("Paris is nice.", metadata={"importance": 0.9})
    assert entry1.importance == 0.9
    assert len(manager.working) == 1
    assert await manager.episodic.count() == 1

    # Store user interaction
    await manager.store_interaction(Role.USER, "What about Berlin?")
    assert len(manager.working) == 2
    assert await manager.episodic.count() == 2

    # Retrieve context
    results = await manager.retrieve("Tell me about Paris", top_k=2)
    assert len(results) == 2
    # Paris should be top rank (due to exact match of dummy_embed logic)
    assert results[0].entry.content == "Paris is nice."

    # Consolidation promotion: access count logic.
    # When we search, the access_count of the returned entries increases by 1.
    # Let's verify our query increase logic. First search did results[0].entry.access_count += 1
    # Let's perform two more searches to hit access_count = 3
    await manager.retrieve("Tell me about Paris", top_k=1)
    await manager.retrieve("Tell me about Paris", top_k=1)

    entry = await manager.episodic.get(entry1.id)
    assert entry.access_count >= 3

    # Consolidation
    promoted = await manager.consolidate()
    assert promoted == 1
    assert await manager.semantic.count() == 1

    # Check stats
    stats = await manager.get_stats()
    assert stats["working_count"] == 2
    assert stats["episodic_count"] == 2
    assert stats["semantic_count"] == 1
