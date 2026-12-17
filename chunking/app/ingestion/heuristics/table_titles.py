from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Optional

from app.utils.text_processing import is_metadata_line

ElementText = tuple[str, str | None]
MetadataPredicate = Callable[[str], bool]

MAX_LOOKBACK = 5
MAX_PARAGRAPH_LENGTH = 400
MIN_FALLBACK_LENGTH = 10
FALLBACK_LOOKBACK = 2

TABLE_TITLE_PATTERNS = [
    re.compile(r"^(Bảng\s+\d+[\.:]\s*.+)$", re.IGNORECASE),
    re.compile(r"^(Bảng\s+\d+\s*[-–]\s*.+)$", re.IGNORECASE),
    re.compile(r"^(Bảng\s+\d+)\s*$", re.IGNORECASE),
    re.compile(r"^(Table\s+\d+[\.:]\s*.*)$", re.IGNORECASE),
    re.compile(r"^(Phụ\s+lục\s+\d+[\.:]\s*.*)$", re.IGNORECASE),
]


def _match_explicit_table_title(text: str) -> str | None:
    for pattern in TABLE_TITLE_PATTERNS:
        match = pattern.match(text)
        if match:
            return match.group(1).strip()
    return None


def _is_heading_like_fallback(text: str) -> bool:
    return (
        not text.endswith(".")
        or text.isupper()
        or text.istitle()
        or re.match(r"^\d+[\.)]\s+.+", text) is not None
    )


def find_table_title_from_previous_elements(
    elements: Sequence[ElementText],
    table_index: int,
    *,
    metadata_predicate: MetadataPredicate = is_metadata_line,
) -> Optional[str]:
    """Find a likely table title from preceding primitive elements."""
    max_lookback = min(MAX_LOOKBACK, table_index)

    for i in range(1, max_lookback + 1):
        prev_index = table_index - i
        if prev_index < 0:
            break

        elem_type, raw_text = elements[prev_index]
        if elem_type != "paragraph":
            continue

        text = str(raw_text or "").strip()
        if not text:
            continue

        if len(text) > MAX_PARAGRAPH_LENGTH:
            break

        if metadata_predicate(text):
            continue

        explicit_title = _match_explicit_table_title(text)
        if explicit_title:
            return explicit_title

        if MIN_FALLBACK_LENGTH <= len(text) <= MAX_PARAGRAPH_LENGTH:
            if _is_heading_like_fallback(text) and i <= FALLBACK_LOOKBACK:
                return text

    return None
