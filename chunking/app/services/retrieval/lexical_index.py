"""BM25 keyword search over a workspace collection, fused with dense search by RRF.

Dense embeddings match meaning but not rare exact strings: product names
("CloudDesk", "CheckOut"), equipment codes ("AB12", "X7Q") and abbreviations
often rank below chunks that are merely about the same topic. BM25 matches
those strings exactly; Reciprocal Rank Fusion merges the two ranked lists
without having to calibrate their scores against each other.

Same design as ``app/utils/RRF_retrieval.py`` (pyvi word segmentation,
rank_bm25, RRF k=60), which was only used by an offline eval script. Changes:
the index lives in memory and is rebuilt when the collection's point count
changes (upload/delete), instead of a pickle that goes stale; and it honours
the same ``chunk_types`` / ``document_ids`` filters as the dense query.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import logging
import re
from threading import Lock

from app.domain import ChunkType, RetrievedChunk

logger = logging.getLogger(__name__)

_WORD = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lowercase Vietnamese word segmentation ("đăng nhập" -> "đăng_nhập").
    Punctuation is dropped. Falls back to syllables if pyvi is missing."""
    text = text.lower().strip()
    try:
        from pyvi import ViTokenizer

        text = ViTokenizer.tokenize(text)
    except ImportError:  # pragma: no cover - pyvi is in requirements
        pass
    return [t for t in text.split() if _WORD.search(t)]


def rrf_fuse(rankings: Sequence[Sequence[str]], *, k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion: score(id) = sum over lists of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda item_id: -scores[item_id])


@dataclass
class _Index:
    version: int
    chunks: list[RetrievedChunk]
    bm25: object


class LexicalIndex:
    def __init__(
        self,
        *,
        list_chunks: Callable[[str], list[RetrievedChunk]],
        collection_version: Callable[[str], int],
    ) -> None:
        """list_chunks(collection) returns every chunk (all types);
        collection_version(collection) changes whenever the collection does
        (the point count is enough: ingest only appends or deletes)."""
        self._list_chunks = list_chunks
        self._collection_version = collection_version
        self._indexes: dict[str, _Index] = {}
        self._lock = Lock()

    def search(
        self,
        collection: str,
        question: str,
        *,
        limit: int,
        chunk_types: Sequence[str | ChunkType] | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        index = self._get_index(collection)
        tokens = tokenize(question)
        if index is None or not tokens:
            return []
        types = {ChunkType(t) if not isinstance(t, ChunkType) else t for t in (chunk_types or [])}
        docs = {d for d in (document_ids or []) if str(d).strip()}
        scores = index.bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        out: list[RetrievedChunk] = []
        for i in order:
            if scores[i] <= 0 or len(out) >= limit:
                break
            chunk = index.chunks[i]
            if types and chunk.chunk_type not in types:
                continue
            if docs and chunk.document_id not in docs:
                continue
            out.append(chunk)
        return out

    def _get_index(self, collection: str) -> _Index | None:
        version = self._collection_version(collection)
        with self._lock:
            cached = self._indexes.get(collection)
            if cached is not None and cached.version == version:
                return cached
            chunks = self._list_chunks(collection)
            if not chunks:
                self._indexes.pop(collection, None)
                return None
            from rank_bm25 import BM25Okapi

            corpus = [tokenize(f"{c.title} {c.content}") for c in chunks]
            index = _Index(version=version, chunks=chunks, bm25=BM25Okapi(corpus))
            self._indexes[collection] = index
            logger.info("BM25 index for %s: %s chunks", collection, len(chunks))
            return index
