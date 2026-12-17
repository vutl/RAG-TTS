from __future__ import annotations

from collections.abc import Sequence
from typing import Any
import logging

from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

from app.core.config import settings
from app.domain import ChunkType, ParsedChunk, RetrievedChunk
from app.services.vector.vector_interfaces import VectorService
from app.services.vector.vector_mappers import (
    build_points,
    build_query_filter,
    normalize_legacy_payload,
    point_id,
    to_retrieved_chunk,
    validate_upsert_inputs,
)

logger = logging.getLogger(__name__)


class QdrantVectorService(VectorService):
    def __init__(self, url: str | None = None):
        self.url = url or settings.qdrant.url
        self.client = QdrantClient(
            url=self.url,
            timeout=settings.qdrant.timeout,
            check_compatibility=False,
        )
        self.async_client = AsyncQdrantClient(
            url=self.url,
            timeout=settings.qdrant.timeout,
        )

    def ensure_workspace_collection(
        self,
        workspace_collection: str,
        *,
        vector_size: int = 1024,
    ) -> None:
        if self.client.collection_exists(workspace_collection):
            return
        self.client.create_collection(
            collection_name=workspace_collection,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    async def async_ensure_workspace_collection(
        self,
        workspace_collection: str,
        *,
        vector_size: int = 1024,
    ) -> None:
        if await self.async_client.collection_exists(workspace_collection):
            return
        await self.async_client.create_collection(
            collection_name=workspace_collection,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    async def async_upsert_document_chunks(
        self,
        *,
        workspace_collection: str,
        document_name: str,
        chunks: Sequence[ParsedChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        vector_size = validate_upsert_inputs(chunks=chunks, embeddings=embeddings)
        if vector_size is None:
            return 0

        await self.async_ensure_workspace_collection(
            workspace_collection,
            vector_size=vector_size,
        )
        points = build_points(
            chunks=chunks,
            embeddings=embeddings,
            document_name=document_name,
            workspace_collection=workspace_collection,
        )
        await self.async_client.upsert(
            collection_name=workspace_collection,
            points=points,
        )
        return len(points)

    def upsert_document_chunks(
        self,
        *,
        workspace_collection: str,
        document_name: str,
        chunks: Sequence[ParsedChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        vector_size = validate_upsert_inputs(chunks=chunks, embeddings=embeddings)
        if vector_size is None:
            return 0

        self.ensure_workspace_collection(
            workspace_collection,
            vector_size=vector_size,
        )
        points = build_points(
            chunks=chunks,
            embeddings=embeddings,
            document_name=document_name,
            workspace_collection=workspace_collection,
        )
        self.client.upsert(
            collection_name=workspace_collection,
            points=points,
        )
        return len(points)

    async def async_query_workspace(
        self,
        *,
        workspace_collection: str,
        query_vector: Sequence[float],
        limit: int = 10,
        chunk_types: Sequence[str | ChunkType] | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        query_filter = build_query_filter(
            chunk_types=chunk_types,
            document_ids=document_ids,
        )
        response = await self.async_client.query_points(
            collection_name=workspace_collection,
            query=list(query_vector),
            query_filter=query_filter,
            limit=limit,
        )
        return [to_retrieved_chunk(point) for point in response.points]

    def query_workspace(
        self,
        *,
        workspace_collection: str,
        query_vector: Sequence[float],
        limit: int = 10,
        chunk_types: Sequence[str | ChunkType] | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        query_filter = build_query_filter(
            chunk_types=chunk_types,
            document_ids=document_ids,
        )
        response = self.client.query_points(
            collection_name=workspace_collection,
            query=list(query_vector),
            query_filter=query_filter,
            limit=limit,
        )
        return [to_retrieved_chunk(point) for point in response.points]

    def delete_document(self, *, workspace_collection: str, document_id: str) -> bool:
        if not self.client.collection_exists(workspace_collection):
            return False

        self.client.delete(
            collection_name=workspace_collection,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=document_id),
                    )
                ]
            ),
        )
        return True

    def list_workspace_documents(self, workspace_collection: str) -> list[str]:
        if not self.client.collection_exists(workspace_collection):
            return []

        points = self._scroll_records(
            workspace_collection,
            limit=10000,
            with_vectors=False,
        )
        document_ids = {
            str(point.payload.get("document_id", "")).strip()
            for point in points
            if point.payload
        }
        return sorted(document_id for document_id in document_ids if document_id)

    def list_workspace_chunks(
        self,
        workspace_collection: str,
        *,
        chunk_types: Sequence[str | ChunkType] | None = None,
        document_ids: Sequence[str] | None = None,
        limit: int = 10000,
    ) -> list[RetrievedChunk]:
        if not self.client.collection_exists(workspace_collection):
            return []

        scroll_filter = build_query_filter(
            chunk_types=chunk_types,
            document_ids=document_ids,
        )
        records = self._scroll_records(
            workspace_collection,
            scroll_filter=scroll_filter,
            limit=limit,
            with_vectors=False,
        )
        return [to_retrieved_chunk(record) for record in records]

    def delete_workspace_collection(self, workspace_collection: str) -> bool:
        if not self.client.collection_exists(workspace_collection):
            return False
        self.client.delete_collection(collection_name=workspace_collection)
        return True

    def migrate_legacy_document_collection(
        self,
        *,
        source_collection: str,
        workspace_collection: str,
        workspace_id: str,
        document_id: str,
        document_name: str,
    ) -> int:
        if not source_collection or source_collection == workspace_collection:
            return 0
        if not self.client.collection_exists(source_collection):
            return 0

        source_info = self.client.get_collection(source_collection)
        vector_params = source_info.config.params.vectors
        vector_size = getattr(vector_params, "size", 1024) or 1024
        self.ensure_workspace_collection(
            workspace_collection,
            vector_size=vector_size,
        )

        records = self._scroll_records(
            source_collection,
            limit=10000,
            with_vectors=True,
        )
        if not records:
            self.delete_workspace_collection(source_collection)
            return 0

        points = []
        for record in records:
            payload = dict(record.payload or {})
            chunk_ref = str(payload.get("chunk_id", "")).strip() or str(payload.get("chunk_index", ""))
            points.append(
                PointStruct(
                    id=point_id(document_id, chunk_ref),
                    vector=list(record.vector or []),
                    payload=normalize_legacy_payload(
                        payload=payload,
                        workspace_collection=workspace_collection,
                        workspace_id=workspace_id,
                        document_id=document_id,
                        document_name=document_name,
                    ),
                )
            )

        self.client.upsert(
            collection_name=workspace_collection,
            points=points,
        )
        self.delete_workspace_collection(source_collection)
        return len(points)

    def list_collections(self) -> list[dict[str, Any]]:
        collections = self.client.get_collections().collections
        result = []
        for col in collections:
            try:
                info = self.client.get_collection(col.name)
                result.append(
                    {
                        "name": col.name,
                        "points_count": getattr(info, "points_count", 0),
                        "status": (
                            getattr(info.status, "value", "unknown")
                            if info.status
                            else "unknown"
                        ),
                    }
                )
            except Exception as exc:
                logger.warning("Lỗi khi lấy info collection '%s': %s", col.name, exc)
                result.append({"name": col.name, "points_count": -1, "status": "error"})
        return result

    def get_collection_info(self, workspace_collection: str) -> dict[str, Any] | None:
        if not self.client.collection_exists(workspace_collection):
            return None
        info = self.client.get_collection(workspace_collection)
        return {
            "name": workspace_collection,
            "points_count": getattr(info, "points_count", 0),
            "status": getattr(info.status, "value", "unknown") if info.status else "unknown",
        }

    def delete_collection_by_name(self, workspace_collection: str) -> bool:
        return self.delete_workspace_collection(workspace_collection)

    def collection_exists(self, workspace_collection: str) -> bool:
        return self.client.collection_exists(workspace_collection)

    def _scroll_records(
        self,
        workspace_collection: str,
        *,
        scroll_filter: Filter | None = None,
        limit: int,
        with_vectors: bool,
    ) -> list[Any]:
        records: list[Any] = []
        offset = None
        remaining = limit

        while remaining > 0:
            page_size = min(remaining, 256)
            page, next_offset = self.client.scroll(
                workspace_collection,
                scroll_filter=scroll_filter,
                limit=page_size,
                offset=offset,
                with_vectors=with_vectors,
            )
            if not page:
                break
            records.extend(page)
            remaining -= len(page)
            if next_offset is None:
                break
            offset = next_offset

        return records
