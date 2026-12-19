from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence

from app.domain import (
    ChunkType,
    ParsedTable,
    RetrievedChunk,
    RetrievedImage,
    RetrievalResult,
)
from app.services.document.asset_service import AssetService
from app.services.ml.embedding_service import EmbeddingService
from app.core.config import get_settings
from app.services.ml.reranker_service import RerankerService
from app.services.retrieval.lexical_index import LexicalIndex, rrf_fuse
from app.services.vector.vector_interfaces import VectorService

logger = logging.getLogger(__name__)

RETRIEVAL_MODES = ("dense", "hybrid")


def fuse_chunks(
    dense: list[RetrievedChunk],
    keyword: list[RetrievedChunk],
    *,
    k: int = 60,
) -> list[RetrievedChunk]:
    """RRF over the two candidate lists, keyed by point id."""
    by_id = {c.point_id: c for c in keyword}
    by_id.update({c.point_id: c for c in dense})  # keep the dense copy (it carries the vector score)
    order = rrf_fuse([[c.point_id for c in dense], [c.point_id for c in keyword]], k=k)
    return [by_id[point_id] for point_id in order]


class RetrieverService:
    def __init__(
        self,
        *,
        embedding_service: EmbeddingService,
        vector_service: VectorService,
        reranker_service: RerankerService,
        asset_service: AssetService,
        retrieval_mode: str | None = None,
        rrf_k: int | None = None,
        lexical_index: LexicalIndex | None = None,
    ) -> None:
        settings = get_settings()
        self.embedding_service = embedding_service
        self.vector_service = vector_service
        self.reranker_service = reranker_service
        self.asset_service = asset_service
        self.retrieval_mode = (retrieval_mode or settings.RETRIEVAL_MODE).strip().lower()
        if self.retrieval_mode not in RETRIEVAL_MODES:
            raise ValueError(f"RETRIEVAL_MODE must be one of {RETRIEVAL_MODES}, got {self.retrieval_mode!r}")
        self.rrf_k = rrf_k or settings.HYBRID_RRF_K
        self.lexical_index = lexical_index
        if self.retrieval_mode == "hybrid" and self.lexical_index is None:
            self.lexical_index = LexicalIndex(
                list_chunks=lambda collection: vector_service.list_workspace_chunks(collection),
                collection_version=self._collection_version,
            )

    def _collection_version(self, collection: str) -> int:
        info = self.vector_service.get_collection_info(collection) or {}
        return int(info.get("points_count") or 0)

    async def retrieve(
        self,
        *,
        question: str,
        workspace_collection: str,
        chunk_types: Sequence[str | ChunkType] | None = None,
        document_ids: Sequence[str] | None = None,
        initial_k: int = 15,
        final_k: int = 5,
    ) -> RetrievalResult:
        if not workspace_collection.strip():
            return RetrievalResult.empty(question)

        limit = max(initial_k, final_k)
        chunks = await self._candidates(question, workspace_collection, chunk_types, document_ids, limit)

        reranked_chunks = await asyncio.to_thread(
            self._select_chunks_with_fallback,
            question,
            chunks,
            final_k,
        )

        result = self._build_result(question=question, chunks=reranked_chunks)
        result.metadata.update(
            {
                "workspace_collection": workspace_collection,
                "initial_k": initial_k,
                "final_k": final_k,
                "chunk_types": [
                    chunk_type.value if isinstance(chunk_type, ChunkType) else str(chunk_type)
                    for chunk_type in (chunk_types or [])
                ],
                "document_ids": [doc_id for doc_id in (document_ids or []) if str(doc_id).strip()],
            }
        )
        return result

    async def _candidates(
        self,
        question: str,
        workspace_collection: str,
        chunk_types: Sequence[str | ChunkType] | None,
        document_ids: Sequence[str] | None,
        limit: int,
    ) -> list[RetrievedChunk]:
        """Dense top-``limit``; in hybrid mode fused by RRF with BM25 top-``limit``."""
        query_vector = (await self.embedding_service.encode_async([question]))[0]
        chunks = await self.vector_service.async_query_workspace(
            workspace_collection=workspace_collection,
            query_vector=query_vector,
            limit=limit,
            chunk_types=chunk_types,
            document_ids=document_ids,
        )
        if self.retrieval_mode != "hybrid" or self.lexical_index is None:
            return chunks
        try:
            keyword_chunks = await asyncio.to_thread(
                self.lexical_index.search,
                workspace_collection,
                question,
                limit=limit,
                chunk_types=chunk_types,
                document_ids=document_ids,
            )
        except Exception as exc:  # keyword search is an add-on: never fail the query
            logger.warning("BM25 search failed, using dense results only: %s", exc)
            return chunks
        return fuse_chunks(chunks, keyword_chunks, k=self.rrf_k)[:limit]

    def _select_chunks_with_fallback(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []

        texts = []
        for chunk in chunks:
            title = chunk.title.strip()
            content = chunk.content.strip()
            texts.append(f"{title}. {content}" if title else content)

        try:
            reranked_indices = self.reranker_service.rerank(question, texts, top_k)
            return [chunks[index] for index in reranked_indices if index < len(chunks)]
        except Exception as exc:
            logger.warning(
                "Reranker unavailable, fallback to raw vector ranking: %s",
                exc,
            )
            return chunks[:top_k]

    def _build_result(
        self,
        *,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> RetrievalResult:
        citations = []
        image_refs = []
        table_refs = []

        seen_citations: set[tuple[str, str, int | None, tuple[str, ...]]] = set()
        seen_images: set[tuple[str, str]] = set()
        seen_tables: set[tuple[str, str]] = set()

        for chunk in chunks:
            citation = chunk.citation
            citation_key = (
                citation.document_id,
                citation.document_name,
                citation.page_no,
                tuple(citation.heading_path),
            )
            if citation_key not in seen_citations:
                seen_citations.add(citation_key)
                citations.append(citation)

            for image in self._resolve_images(chunk):
                image_key = (chunk.document_id, image.image_id)
                if image_key in seen_images:
                    continue
                seen_images.add(image_key)
                image_refs.append(image)

            for table in self._resolve_tables(chunk):
                table_key = (chunk.document_id, table.table_id)
                if table_key in seen_tables:
                    continue
                seen_tables.add(table_key)
                table_refs.append(table)

        return RetrievalResult(
            query=question,
            chunks=chunks,
            citations=citations,
            image_refs=image_refs,
            table_refs=table_refs,
            metadata={"retrieved_chunk_count": len(chunks)},
        )

    def _resolve_images(self, chunk: RetrievedChunk) -> list[RetrievedImage]:
        image_ids = [str(image_id).strip() for image_id in chunk.image_refs if str(image_id).strip()]
        if chunk.chunk_type is ChunkType.IMAGE and not image_ids:
            fallback_image_id = str(chunk.metadata.get("image_id") or chunk.chunk_id).strip()
            if fallback_image_id:
                image_ids.append(fallback_image_id)
                chunk.image_refs = [fallback_image_id]

        images: list[RetrievedImage] = []
        for image_id in image_ids:
            resolved = self.asset_service.resolve_image(chunk.document_id, image_id)
            metadata = {
                "document_id": chunk.document_id,
                "document_name": chunk.document_name,
                **dict(chunk.metadata),
            }
            file_path = ""
            page_no = int(chunk.page_no or 0)
            caption = chunk.content
            width = 0
            height = 0

            if resolved is not None:
                file_path = str(
                    resolved.get("resolved_path")
                    or resolved.get("file_path")
                    or ""
                )
                page_no = int(resolved.get("page_no") or page_no)
                caption = str(resolved.get("caption") or caption)
                width = int(resolved.get("width") or 0)
                height = int(resolved.get("height") or 0)
                metadata.update(resolved)
            else:
                file_path = str(metadata.get("image_link") or "")
                width = int(metadata.get("width") or 0)
                height = int(metadata.get("height") or 0)

            images.append(
                RetrievedImage(
                    image_id=image_id,
                    page_no=page_no,
                    file_path=file_path,
                    caption=caption,
                    width=width,
                    height=height,
                    score=chunk.score,
                    metadata=metadata,
                )
            )

        return images

    def _resolve_tables(self, chunk: RetrievedChunk) -> list[ParsedTable]:
        tables: list[ParsedTable] = []

        if chunk.chunk_type is ChunkType.TABLE:
            table_id = (
                str(chunk.table_refs[0]).strip()
                if chunk.table_refs
                else str(chunk.chunk_id).strip()
            )
            if table_id:
                tables.append(
                    ParsedTable(
                        table_id=table_id,
                        content_markdown=chunk.content,
                        page_no=int(chunk.page_no or 0),
                        caption=chunk.title,
                        metadata={
                            "document_id": chunk.document_id,
                            "document_name": chunk.document_name,
                            "score": chunk.score,
                            **dict(chunk.metadata),
                        },
                    )
                )

        for table_ref in chunk.table_refs:
            table_id = str(table_ref).strip()
            if not table_id:
                continue
            if any(existing.table_id == table_id for existing in tables):
                continue
            tables.append(
                ParsedTable(
                    table_id=table_id,
                    content_markdown="",
                    page_no=int(chunk.page_no or 0),
                    caption="",
                    metadata={
                        "document_id": chunk.document_id,
                        "document_name": chunk.document_name,
                        "score": chunk.score,
                        "unresolved": True,
                        **dict(chunk.metadata),
                    },
                )
            )

        return tables
