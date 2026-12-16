from __future__ import annotations

from typing import Generic, TypeVar


T = TypeVar("T")


class OrderedResultBuffer(Generic[T]):
    """Re-sequence results that finish out of order.

    TTS workers synthesize segments in parallel, so segment 2 can finish before
    segment 1. The browser must still play 0, 1, 2, ... This buffer holds early
    results and releases the longest in-order run as soon as the next expected
    sequence number arrives.
    """

    def __init__(self, start: int = 0) -> None:
        self._next = start
        self._pending: dict[int, T] = {}

    @property
    def next_expected(self) -> int:
        return self._next

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def push(self, seq: int, item: T) -> list[T]:
        if seq < self._next or seq in self._pending:
            raise ValueError(f"duplicate or stale sequence number: {seq}")
        self._pending[seq] = item
        ready: list[T] = []
        while self._next in self._pending:
            ready.append(self._pending.pop(self._next))
            self._next += 1
        return ready
