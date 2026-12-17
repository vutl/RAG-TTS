from __future__ import annotations

from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
import re

from app.domain import ChunkType, ParsedChunk


@dataclass(slots=True)
class DedupStats:
    input: int
    output: int
    noise_removed: int = 0
    exact_removed: int = 0
    near_removed: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


class ChunkDedupService:
    def __init__(
        self,
        *,
        min_text_chars: int = 40,
        near_duplicate_threshold: float = 0.96,
    ) -> None:
        self.min_text_chars = min_text_chars
        self.near_duplicate_threshold = near_duplicate_threshold

    def deduplicate(self, chunks: list[ParsedChunk]) -> tuple[list[ParsedChunk], DedupStats]:
        stats = DedupStats(input=len(chunks), output=0)

        filtered_chunks: list[ParsedChunk] = []
        seen_exact: set[tuple[str, str]] = set()

        for chunk in chunks:
            if self._is_noise(chunk):
                stats.noise_removed += 1
                continue

            exact_signature = self._exact_signature(chunk)
            if exact_signature is not None and exact_signature in seen_exact:
                stats.exact_removed += 1
                continue

            if exact_signature is not None:
                seen_exact.add(exact_signature)
            filtered_chunks.append(chunk)

        deduped_chunks: list[ParsedChunk] = []
        text_kept: list[tuple[str, str]] = []

        for chunk in filtered_chunks:
            if chunk.chunk_type is ChunkType.TEXT:
                normalized_title = _normalize_text(chunk.title)
                normalized_content = _normalize_text(chunk.content)
                if self._is_near_duplicate(
                    normalized_title,
                    normalized_content,
                    text_kept,
                ):
                    stats.near_removed += 1
                    continue
                text_kept.append((normalized_title, normalized_content))

            deduped_chunks.append(chunk)

        stats.output = len(deduped_chunks)
        self._reindex_chunks(deduped_chunks)
        return deduped_chunks, stats

    def _is_noise(self, chunk: ParsedChunk) -> bool:
        normalized_title = _normalize_text(chunk.title)
        normalized_content = _normalize_text(chunk.content)

        if not normalized_title and not normalized_content:
            return True

        if chunk.chunk_type is not ChunkType.TEXT:
            return False

        combined = f"{normalized_title} {normalized_content}".strip()
        return len(combined) < self.min_text_chars

    def _exact_signature(self, chunk: ParsedChunk) -> tuple[str, str] | None:
        normalized_title = _normalize_text(chunk.title)
        normalized_content = _normalize_text(chunk.content)

        if chunk.chunk_type is ChunkType.IMAGE:
            return None

        if chunk.chunk_type is ChunkType.TABLE:
            return (
                chunk.chunk_type.value,
                normalized_content,
            )

        return (
            chunk.chunk_type.value,
            f"{normalized_title}::{normalized_content}",
        )

    def _is_near_duplicate(
        self,
        normalized_title: str,
        normalized_content: str,
        kept_texts: list[tuple[str, str]],
    ) -> bool:
        if len(normalized_content) < 120:
            return False

        current_text = f"{normalized_title}\n{normalized_content}".strip()
        for kept_title, kept_content in kept_texts:
            if kept_title != normalized_title:
                continue

            kept_text = f"{kept_title}\n{kept_content}".strip()
            similarity = SequenceMatcher(None, current_text, kept_text).ratio()
            if similarity >= self.near_duplicate_threshold:
                return True

        return False

    @staticmethod
    def _reindex_chunks(chunks: list[ParsedChunk]) -> None:
        for index, chunk in enumerate(chunks, start=1):
            chunk.chunk_index = index


def _normalize_text(value: str) -> str:
    value = (value or "").strip().lower()
    value = re.sub(r"\s+", " ", value)
    return value
