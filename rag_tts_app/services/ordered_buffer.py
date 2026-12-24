from __future__ import annotations

from collections import defaultdict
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


class OrderedStreamBuffer(Generic[T]):
    """Like OrderedResultBuffer, but every sequence number is a stream of items that ends
    with ``close(seq)``.

    TTS workers stream each segment as several short audio pieces. Pieces of the segment
    being played (``next_expected``) pass straight through, so playback starts after the
    first piece instead of the whole segment. Pieces of later segments are held until every
    earlier segment is closed, so the browser still plays 0, 1, 2, ... in order.
    """

    def __init__(self, start: int = 0) -> None:
        self._next = start
        self._held: dict[int, list[T]] = defaultdict(list)
        self._closed: set[int] = set()

    @property
    def next_expected(self) -> int:
        return self._next

    @property
    def pending_count(self) -> int:
        return sum(len(v) for v in self._held.values())

    def push(self, seq: int, item: T) -> list[T]:
        if seq < self._next or seq in self._closed:
            raise ValueError(f"item for a closed sequence number: {seq}")
        if seq == self._next:
            return [item]
        self._held[seq].append(item)
        return []

    def close(self, seq: int) -> list[T]:
        if seq < self._next or seq in self._closed:
            raise ValueError(f"duplicate or stale close: {seq}")
        self._closed.add(seq)
        ready: list[T] = []
        while self._next in self._closed:
            self._closed.remove(self._next)
            self._next += 1
            ready.extend(self._held.pop(self._next, []))
        return ready
