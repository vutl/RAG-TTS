from __future__ import annotations

from collections.abc import Sequence
from typing import Any
import uuid

from qdrant_client.models import FieldCondition, Filter, MatchValue, PointStruct

from app.domain import ChunkType, ParsedChunk, RetrievedChunk


def point_id(document_id: str, chunk_ref: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{chunk_ref}"))


def validate_upsert_inputs(
    *,
    chunks: Sequence[ParsedChunk],
    embeddings: Sequence[Sequence[float]],
) -> int | None:
    if not chunks:
        return None
    if len(chunks) != len(embeddings):
        raise ValueError("Số chunk và số embedding không khớp.")
    return len(embeddings[0]) if embeddings else 1024


def build_point(
    *,
    chunk: ParsedChunk,
    embedding: Sequence[float],
    document_name: str,
    workspace_collection: str,
) -> PointStruct:
    return PointStruct(
        id=point_id(
            chunk.document_id,
            chunk.chunk_id or str(chunk.chunk_index),
        ),
        vector=list(embedding),
        payload=build_chunk_payload(
            chunk=chunk,
            document_name=document_name,
            workspace_collection=workspace_collection,
        ),
    )


def build_points(
    *,
    chunks: Sequence[ParsedChunk],
    embeddings: Sequence[Sequence[float]],
    document_name: str,
    workspace_collection: str,
) -> list[PointStruct]:
    return [
        build_point(
            chunk=chunk,
            embedding=embeddings[index],
            document_name=document_name,
            workspace_collection=workspace_collection,
        )
        for index, chunk in enumerate(chunks)
    ]


def build_chunk_payload(
    *,
    chunk: ParsedChunk,
    document_name: str,
    workspace_collection: str,
) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "chunk_index": chunk.chunk_index,
        "type": chunk.chunk_type.value,
        "chunk_type": chunk.chunk_type.value,
        "title": chunk.title,
        "content": chunk.content,
        "document_id": chunk.document_id,
        "document_name": document_name,
        "workspace_id": chunk.workspace_id,
        "collection_name": workspace_collection,
        "page_no": chunk.page_no,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "heading_path": list(chunk.heading_path),
        "image_refs": list(chunk.image_refs),
        "table_refs": list(chunk.table_refs),
        "source_file": chunk.source_file,
        "metadata": sanitize_chunk_metadata(chunk.extra_metadata),
    }


def sanitize_chunk_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    if not metadata:
        return {}

    sanitized = dict(metadata)
    for key in [
        "base64",
        "image_link",
        "filename",
        "width",
        "height",
        "format",
        "hash",
        "table_number",
    ]:
        sanitized.pop(key, None)
    return sanitized


def normalize_chunk_type(raw_chunk_type: str) -> ChunkType:
    try:
        return ChunkType(str(raw_chunk_type).lower())
    except ValueError:
        return ChunkType.TEXT


def build_query_filter(
    *,
    chunk_types: Sequence[str | ChunkType] | None,
    document_ids: Sequence[str] | None,
) -> Filter | None:
    must_conditions: list[Any] = []

    if document_ids:
        cleaned_document_ids = [doc_id.strip() for doc_id in document_ids if doc_id and doc_id.strip()]
        if cleaned_document_ids:
            must_conditions.append(
                Filter(
                    should=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=document_id),
                        )
                        for document_id in cleaned_document_ids
                    ]
                )
            )

    if chunk_types:
        cleaned_chunk_types = [
            chunk_type.value if isinstance(chunk_type, ChunkType) else str(chunk_type).strip().lower()
            for chunk_type in chunk_types
            if str(chunk_type).strip()
        ]
        if cleaned_chunk_types:
            must_conditions.append(
                Filter(
                    should=[
                        FieldCondition(
                            key=field_name,
                            match=MatchValue(value=chunk_type),
                        )
                        for field_name in ("chunk_type", "type")
                        for chunk_type in cleaned_chunk_types
                    ]
                )
            )

    return Filter(must=must_conditions) if must_conditions else None


def to_retrieved_chunk(point: Any) -> RetrievedChunk:
    payload = point.payload or {}
    metadata = dict(payload.get("metadata") or {})
    metadata.setdefault("page_start", payload.get("page_start"))
    metadata.setdefault("page_end", payload.get("page_end"))
    metadata.setdefault("collection_name", payload.get("collection_name"))
    metadata.setdefault("workspace_id", payload.get("workspace_id"))
    metadata.setdefault("chunk_type", payload.get("chunk_type") or payload.get("type"))

    return RetrievedChunk(
        point_id=str(getattr(point, "id", "")),
        chunk_id=str(payload.get("chunk_id", "")),
        document_id=str(payload.get("document_id", "")),
        document_name=str(payload.get("document_name", "")),
        chunk_type=normalize_chunk_type(
            str(payload.get("chunk_type") or payload.get("type", ChunkType.TEXT.value))
        ),
        title=str(payload.get("title", "")),
        content=str(payload.get("content", "")),
        score=float(getattr(point, "score", 0.0) or 0.0),
        page_no=payload.get("page_no"),
        heading_path=list(payload.get("heading_path") or []),
        image_refs=[str(item) for item in (payload.get("image_refs") or [])],
        table_refs=[str(item) for item in (payload.get("table_refs") or [])],
        source_file=str(payload.get("source_file", "")),
        metadata=metadata,
    )


def normalize_legacy_payload(
    *,
    payload: dict[str, Any],
    workspace_collection: str,
    workspace_id: str,
    document_id: str,
    document_name: str,
) -> dict[str, Any]:
    normalized_payload = dict(payload)
    raw_chunk_type = normalized_payload.get("chunk_type") or normalized_payload.get("type", ChunkType.TEXT.value)
    chunk_type = normalize_chunk_type(str(raw_chunk_type)).value
    normalized_payload["type"] = chunk_type
    normalized_payload["chunk_type"] = chunk_type
    normalized_payload["workspace_id"] = workspace_id
    normalized_payload["document_id"] = normalized_payload.get("document_id") or document_id
    normalized_payload["document_name"] = normalized_payload.get("document_name") or document_name
    normalized_payload["collection_name"] = workspace_collection
    normalized_payload["heading_path"] = list(normalized_payload.get("heading_path") or [])
    normalized_payload["image_refs"] = [str(item) for item in (normalized_payload.get("image_refs") or [])]
    normalized_payload["table_refs"] = [str(item) for item in (normalized_payload.get("table_refs") or [])]
    normalized_payload["source_file"] = str(normalized_payload.get("source_file", ""))
    metadata = dict(normalized_payload.get("metadata") or {})
    metadata.setdefault("workspace_id", workspace_id)
    metadata.setdefault("collection_name", workspace_collection)
    metadata.setdefault("source_file", normalized_payload.get("source_file", ""))
    normalized_payload["metadata"] = metadata
    return normalized_payload
