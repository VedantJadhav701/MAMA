"""
Working Memory

Bounded FIFO buffer holding the most recent N messages.
Implements the "current context window" tier of the
Titans-inspired memory.  When full, the oldest message is
evicted and made available for consolidation.
"""
from __future__ import annotations

from collections import deque

from mama.schemas import Message


class WorkingMemory:
    """
    Fixed-capacity conversation buffer.

    Evicted messages are collected in an overflow list so the
    :class:`MemoryManager` can consolidate them into episodic memory.
    """

    def __init__(self, capacity: int = 20) -> None:
        self._capacity = capacity
        self._buffer: deque[Message] = deque(maxlen=capacity)
        self._overflow: list[Message] = []

    def add(self, message: Message) -> Message | None:
        """
        Append *message*.

        Returns the evicted message if the buffer was full,
        otherwise ``None``.
        """
        evicted: Message | None = None
        if len(self._buffer) == self._capacity:
            evicted = self._buffer[0]
            self._overflow.append(evicted)
        self._buffer.append(message)
        return evicted

    def get_all(self) -> list[Message]:
        return list(self._buffer)

    def get_recent(self, n: int = 5) -> list[Message]:
        items = list(self._buffer)
        return items[-n:] if n < len(items) else items

    def drain_overflow(self) -> list[Message]:
        """Pop and return all evicted messages (for consolidation)."""
        overflow = self._overflow
        self._overflow = []
        return overflow

    def clear(self) -> None:
        self._buffer.clear()
        self._overflow.clear()

    @property
    def is_full(self) -> bool:
        return len(self._buffer) == self._capacity

    def __len__(self) -> int:
        return len(self._buffer)

    def to_string(self) -> str:
        """Human-readable dump for prompt injection."""
        return "\n".join(
            f"[{m.role.value}] {m.content}" for m in self._buffer
        )
