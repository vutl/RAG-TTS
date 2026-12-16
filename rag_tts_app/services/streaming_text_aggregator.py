from __future__ import annotations

import re
import time


_STRONG_PUNCTUATION = frozenset({".", "?", "!", ";", ":"})
# Only used for the first segment: cutting at a comma gets audio out sooner.
_SOFT_PUNCTUATION = frozenset({","})
_CONTROL_TOKEN_RE = re.compile(r"<\|[^>]+>|<[^>]+\|>")


class StreamingTextAggregator:
    """Turn an LLM token stream into segments that are worth sending to TTS.

    Rules, in order:
      1. Cut at strong punctuation followed by whitespace, once the buffer has at
         least ``min_chars`` characters.
      2. If the LLM pauses for ``idle_ms``, flush whatever is buffered (if it is
         at least ``min_chars``).
      3. If the buffer grows past ``max_chars``, cut at the last space near it.

    The *first* segment uses its own, smaller limits and may also cut at a comma.
    Time-to-first-audio is dominated by how long the first segment takes to
    synthesize, so a short first segment is the cheapest latency win.
    """

    def __init__(
        self,
        *,
        min_chars: int,
        max_chars: int,
        idle_ms: int,
        first_min_chars: int | None = None,
        first_max_chars: int | None = None,
    ) -> None:
        self.min_chars = max(1, min_chars)
        self.max_chars = max(self.min_chars + 20, max_chars)
        self.idle_ms = max(50, idle_ms)

        self.first_min_chars = max(1, first_min_chars if first_min_chars is not None else self.min_chars)
        first_max = first_max_chars if first_max_chars is not None else self.max_chars
        self.first_max_chars = max(self.first_min_chars + 10, first_max)

        self._buffer = ""
        self._last_append_at = time.monotonic()
        self._segments_emitted = 0

    # -- limits for the segment currently being built -------------------------
    @property
    def _is_first(self) -> bool:
        return self._segments_emitted == 0

    @property
    def _cur_min(self) -> int:
        return self.first_min_chars if self._is_first else self.min_chars

    @property
    def _cur_max(self) -> int:
        return self.first_max_chars if self._is_first else self.max_chars

    @property
    def _cur_punct(self) -> frozenset[str]:
        return _STRONG_PUNCTUATION | _SOFT_PUNCTUATION if self._is_first else _STRONG_PUNCTUATION

    # -- public API -----------------------------------------------------------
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
        if idle_for_ms >= self.idle_ms and len(self._buffer.strip()) >= self._cur_min:
            return self._pop_ready_segments(force=True)
        return []

    def flush_all(self) -> list[str]:
        if not self._buffer.strip():
            return []
        tail = self._buffer.strip()
        self._buffer = ""
        self._segments_emitted += 1
        return [tail]

    # -- internals ------------------------------------------------------------
    def _pop_ready_segments(self, *, force: bool) -> list[str]:
        out: list[str] = []
        while True:
            segment = self._extract_one_segment(force=force)
            if segment is None:
                break
            out.append(segment)
            self._segments_emitted += 1
            force = False
        return out

    def _extract_one_segment(self, *, force: bool) -> str | None:
        buf = self._buffer
        if not buf.strip():
            self._buffer = ""
            return None

        min_chars, max_chars = self._cur_min, self._cur_max

        punctuation_idx = _find_punctuation_boundary(buf, min_chars=min_chars, punctuation=self._cur_punct)
        if punctuation_idx is not None:
            segment = buf[: punctuation_idx + 1].strip()
            self._buffer = buf[punctuation_idx + 1 :].lstrip()
            return segment if segment else None

        if force and len(buf.strip()) >= min_chars:
            segment = buf.strip()
            self._buffer = ""
            return segment

        if len(buf) >= max_chars:
            cut = _find_safe_cut(buf, preferred=max_chars)
            tail = buf[cut:].strip()
            if not force and tail and len(tail) < min_chars:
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


def _find_punctuation_boundary(text: str, *, min_chars: int, punctuation: frozenset[str]) -> int | None:
    for i, ch in enumerate(text):
        if i + 1 < min_chars:
            continue
        if ch not in punctuation:
            continue
        # Require whitespace after the mark so "3.5" or "v1.2" is not split; the
        # mark at the very end of the buffer waits for the next delta.
        if i + 1 >= len(text) or not text[i + 1].isspace():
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
