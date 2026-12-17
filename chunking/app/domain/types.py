from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Optional


class DocumentStatus(str, Enum):
    UPLOADED = "uploaded"
    PARSING = "parsing"
    INDEXING = "indexing"
    INDEXED = "indexed"
    FAILED = "failed"


class ChunkType(str, Enum):
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"


@dataclass(slots=True)
class WorkspaceRecord:
    workspace_id: str
    name: str
    collection_name: str
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DocumentRecord:
    document_id: str
    workspace_id: str
    original_filename: str
    stored_path: str
    file_type: str
    status: DocumentStatus = DocumentStatus.UPLOADED
    chunk_count: int = 0
    page_count: int = 0
    image_count: int = 0
    table_count: int = 0
    parser_version: str | None = None
    processing_time_ms: int = 0
    asset_dir: str | None = None
    error_message: str | None = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ParsedImage:
    image_id: str
    file_path: str
    page_no: int = 0
    title: str = ""
    caption: str = ""
    width: int = 0
    height: int = 0
    mime_type: str = "image/png"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ParsedTable:
    table_id: str
    content_markdown: str
    page_no: int = 0
    caption: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ParsedChunk:
    chunk_id: str
    document_id: str
    workspace_id: str
    chunk_type: ChunkType
    title: str
    content: str
    source_file: str
    chunk_index: int = 0
    page_no: int | None = None
    page_start: int | None = None
    page_end: int | None = None
    heading_path: list[str] = field(default_factory=list)
    image_refs: list[str] = field(default_factory=list)
    table_refs: list[str] = field(default_factory=list)
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_legacy_chunk(
        cls,
        chunk: dict[str, Any],
        *,
        document_id: str,
        workspace_id: str,
        source_file: str,
    ) -> "ParsedChunk":
        metadata = chunk.get("metadata", {}) or {}
        raw_chunk_type = str(chunk.get("type", ChunkType.TEXT.value)).lower()
        try:
            chunk_type = ChunkType(raw_chunk_type)
        except ValueError:
            chunk_type = ChunkType.TEXT

        page_no = metadata.get("page")
        page_start = metadata.get("page_start")
        page_end = metadata.get("page_end")
        extra_metadata = dict(metadata)
        extra_metadata.pop("base64", None)

        return cls(
            chunk_id=str(chunk.get("chunk_id", "")),
            document_id=document_id,
            workspace_id=workspace_id,
            chunk_type=chunk_type,
            title=str(chunk.get("title", "")),
            content=str(chunk.get("content", "")),
            source_file=source_file,
            chunk_index=int(chunk.get("chunk_id", 0) or 0),
            page_no=page_no,
            page_start=page_start,
            page_end=page_end,
            heading_path=list(metadata.get("heading_path") or []),
            image_refs=[metadata["filename"]] if metadata.get("filename") else [],
            table_refs=[str(metadata["table_number"])] if metadata.get("table_number") else [],
            extra_metadata=extra_metadata,
        )


@dataclass(slots=True)
class ParsedDocument:
    document_id: str
    workspace_id: str
    source_file: str
    file_type: str
    markdown: str = ""
    chunks: list[ParsedChunk] = field(default_factory=list)
    images: list[ParsedImage] = field(default_factory=list)
    tables: list[ParsedTable] = field(default_factory=list)
    page_count: int = 0
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    def to_legacy_result(self) -> dict[str, Any]:
        pdf_file = self.source_file if self.file_type.lower() == "pdf" else None
        doc_file = self.source_file if self.file_type.lower() in {"docx", "txt", "md"} else None
        return {
            "pdf_file": pdf_file,
            "doc_file": doc_file,
            "total_chunks": len(self.chunks),
            "chunks_by_type": {
                "text": sum(1 for c in self.chunks if c.chunk_type is ChunkType.TEXT),
                "table": sum(1 for c in self.chunks if c.chunk_type is ChunkType.TABLE),
                "image": sum(1 for c in self.chunks if c.chunk_type is ChunkType.IMAGE),
            },
            "chunks": [
                {
                    "chunk_id": chunk.chunk_id,
                    "type": chunk.chunk_type.value,
                    "title": chunk.title,
                    "content": chunk.content,
                    "metadata": dict(chunk.extra_metadata),
                }
                for chunk in self.chunks
            ],
        }

    @classmethod
    def from_legacy_result(
        cls,
        result: dict[str, Any],
        *,
        document_id: str,
        workspace_id: str,
        source_file: str,
        file_type: str,
    ) -> "ParsedDocument":
        chunks = [
            ParsedChunk.from_legacy_chunk(
                chunk,
                document_id=document_id,
                workspace_id=workspace_id,
                source_file=source_file,
            )
            for chunk in result.get("chunks", [])
        ]

        images = []
        tables = []
        for chunk in chunks:
            if chunk.chunk_type is ChunkType.IMAGE:
                image_ref = chunk.image_refs[0] if chunk.image_refs else chunk.chunk_id
                image_id = _normalize_asset_id("image", image_ref, fallback=chunk.chunk_id)
                chunk.image_refs = [image_id]
                images.append(
                    ParsedImage(
                        image_id=image_id,
                        file_path=str(chunk.extra_metadata.get("image_link", "")),
                        page_no=chunk.page_no or 0,
                        title=chunk.title,
                        caption=chunk.content,
                        width=int(chunk.extra_metadata.get("width") or 0),
                        height=int(chunk.extra_metadata.get("height") or 0),
                        metadata=dict(chunk.extra_metadata),
                    )
                )
            elif chunk.chunk_type is ChunkType.TABLE:
                table_ref = chunk.table_refs[0] if chunk.table_refs else chunk.chunk_id
                table_id = _normalize_asset_id("table", table_ref, fallback=chunk.chunk_id)
                chunk.table_refs = [table_id]
                tables.append(
                    ParsedTable(
                        table_id=table_id,
                        content_markdown=chunk.content,
                        page_no=chunk.page_no or 0,
                        caption=chunk.title,
                        metadata=dict(chunk.extra_metadata),
                    )
                )

        return cls(
            document_id=document_id,
            workspace_id=workspace_id,
            source_file=source_file,
            file_type=file_type,
            chunks=chunks,
            images=images,
            tables=tables,
            page_count=_estimate_page_count(chunks),
            stats={
                "total_chunks": result.get("total_chunks", len(chunks)),
                "chunks_by_type": dict(result.get("chunks_by_type", {})),
            },
        )


@dataclass(slots=True)
class Citation:
    document_id: str
    document_name: str
    page_no: int | None = None
    heading_path: list[str] = field(default_factory=list)

    def format(self) -> str:
        parts = [self.document_name]
        if self.page_no:
            parts.append(f"p.{self.page_no}")
        if self.heading_path:
            parts.append(" > ".join(self.heading_path))
        return " | ".join(parts)


@dataclass(slots=True)
class RetrievedImage:
    image_id: str
    page_no: int
    file_path: str
    caption: str = ""
    width: int = 0
    height: int = 0
    score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievedChunk:
    point_id: str
    chunk_id: str
    document_id: str
    document_name: str
    chunk_type: ChunkType
    content: str
    title: str = ""
    score: float = 0.0
    page_no: int | None = None
    heading_path: list[str] = field(default_factory=list)
    image_refs: list[str] = field(default_factory=list)
    table_refs: list[str] = field(default_factory=list)
    source_file: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def citation(self) -> Citation:
        return Citation(
            document_id=self.document_id,
            document_name=self.document_name,
            page_no=self.page_no,
            heading_path=self.heading_path,
        )


@dataclass(slots=True)
class RetrievalResult:
    query: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    image_refs: list[RetrievedImage] = field(default_factory=list)
    table_refs: list[ParsedTable] = field(default_factory=list)
    context: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def empty(cls, query: str) -> "RetrievalResult":
        return cls(query=query)


@dataclass(slots=True)
class ProcessingResult:
    document: DocumentRecord
    parsed_document: Optional[ParsedDocument] = None
    indexed_chunk_count: int = 0
    duration_ms: int = 0
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _estimate_page_count(chunks: list[ParsedChunk]) -> int:
    pages = set()
    for chunk in chunks:
        if chunk.page_no:
            pages.add(chunk.page_no)
        if chunk.page_start:
            pages.add(chunk.page_start)
        if chunk.page_end:
            pages.add(chunk.page_end)
    return max(pages) if pages else 0


def _normalize_asset_id(prefix: str, value: str, *, fallback: str) -> str:
    candidate = Path(str(value)).stem.strip().lower()
    candidate = "".join(ch if ch.isalnum() else "_" for ch in candidate)
    candidate = candidate.strip("_")
    if not candidate:
        candidate = str(fallback).strip().lower()
    return f"{prefix}_{candidate}"
