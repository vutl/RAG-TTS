from __future__ import annotations

import re
import time


_STRONG_PUNCTUATION = {".", "?", "!", ";", ":"}
_CONTROL_TOKEN_RE = re.compile(r"<\|[^>]+>|<[^>]+\|>")


class StreamingTextAggregator:
    def __init__(self, *, min_chars: int, max_chars: int, idle_ms: int) -> None:
        self.min_chars = max(1, min_chars)
        self.max_chars = max(self.min_chars + 20, max_chars)
        self.idle_ms = max(50, idle_ms)
        self._buffer = ""
        self._last_append_at = time.monotonic()

    def add_delta(self, delta: str) -> list[str]:
        cleaned = _sanitize_delta(delta)
        if not cleaned:
            return []

        self._buffer += cleaned
        self._last_append_at = time.monotonic()
        return self._pop_ready_segments(force=False)

    def flush_if_idle(self) -> list[str]:
        if not self._buffer.strip():
            return []

        idle_for_ms = (time.monotonic() - self._last_append_at) * 1000.0
        if idle_for_ms >= self.idle_ms and len(self._buffer.strip()) >= self.min_chars:
            return self._pop_ready_segments(force=True)
        return []

    def flush_all(self) -> list[str]:
        if not self._buffer.strip():
            return []
        tail = self._buffer.strip()
        self._buffer = ""
        return [tail]

    def _pop_ready_segments(self, *, force: bool) -> list[str]:
        out: list[str] = []
        while True:
            segment = self._extract_one_segment(force=force)
            if segment is None:
                break
            out.append(segment)
            force = False
        return out

    def _extract_one_segment(self, *, force: bool) -> str | None:
        buf = self._buffer
        if not buf.strip():
            self._buffer = ""
            return None

        punctuation_idx = _find_punctuation_boundary(buf, min_chars=self.min_chars)
        if punctuation_idx is not None:
            segment = buf[: punctuation_idx + 1].strip()
            self._buffer = buf[punctuation_idx + 1 :].lstrip()
            return segment if segment else None

        if force and len(buf.strip()) >= self.min_chars:
            segment = buf.strip()
            self._buffer = ""
            return segment

        if len(buf) >= self.max_chars:
            cut = _find_safe_cut(buf, preferred=self.max_chars)
            tail = buf[cut:].strip()
            if not force and tail and len(tail) < self.min_chars:
                return None
            segment = buf[:cut].strip()
            self._buffer = buf[cut:].lstrip()
            if segment:
                return segment
        return None


def _sanitize_delta(delta: str) -> str:
    text = _CONTROL_TOKEN_RE.sub("", delta)
    text = text.replace("<|channel>", "").replace("<channel|>", "")
    # Drop common thought-channel residues that should not be spoken.
    if text.strip().lower() in {"thought", "analysis", "final"}:
        return ""
    return text


def _find_punctuation_boundary(text: str, *, min_chars: int) -> int | None:
    for i, ch in enumerate(text):
        if i + 1 < min_chars:
            continue
        if ch not in _STRONG_PUNCTUATION:
            continue
        if i + 1 < len(text) and not text[i + 1].isspace():
            continue
        return i
    return None


def _find_safe_cut(text: str, *, preferred: int) -> int:
    if preferred >= len(text):
        return len(text)
    # Prefer breaking on whitespace near the preferred limit.
    window_start = max(0, preferred - 30)
    window_end = min(len(text), preferred + 1)
    chunk = text[window_start:window_end]
    local_idx = chunk.rfind(" ")
    if local_idx > 0:
        return window_start + local_idx
    return preferred
