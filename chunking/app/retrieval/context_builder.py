from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.domain import (
    ChunkType,
    Citation,
    ParsedTable,
    RetrievedChunk,
    RetrievedImage,
    RetrievalResult,
)


@dataclass(slots=True)
class ContextBuildResult:
    text: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    images: list[RetrievedImage] = field(default_factory=list)
    tables: list[ParsedTable] = field(default_factory=list)
    image_display_map: dict[tuple[str, str], str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class ContextBuilder:
    def merge_results(
        self,
        query: str,
        results: list[RetrievalResult],
    ) -> RetrievalResult:
        if not results:
            return RetrievalResult.empty(query)

        merged = RetrievalResult.empty(query)
        seen_point_ids: set[str] = set()
        seen_citations: set[tuple[str, str, int | None, tuple[str, ...]]] = set()
        seen_images: set[tuple[str, str]] = set()
        seen_tables: set[tuple[str, str]] = set()
        workspace_collections: list[str] = []

        for result in results:
            workspace_collection = str(
                result.metadata.get("workspace_collection", "")
            ).strip()
            if workspace_collection and workspace_collection not in workspace_collections:
                workspace_collections.append(workspace_collection)

            for chunk in result.chunks:
                if chunk.point_id in seen_point_ids:
                    continue
                seen_point_ids.add(chunk.point_id)
                merged.chunks.append(chunk)

            for citation in result.citations:
                citation_key = (
                    citation.document_id,
                    citation.document_name,
                    citation.page_no,
                    tuple(citation.heading_path),
                )
                if citation_key in seen_citations:
                    continue
                seen_citations.add(citation_key)
                merged.citations.append(citation)

            for image in result.image_refs:
                image_key = (
                    str(image.metadata.get("document_id", "")).strip(),
                    image.image_id,
                )
                if image_key in seen_images:
                    continue
                seen_images.add(image_key)
                merged.image_refs.append(image)

            for table in result.table_refs:
                table_key = (
                    str(table.metadata.get("document_id", "")).strip(),
                    table.table_id,
                )
                if table_key in seen_tables:
                    continue
                seen_tables.add(table_key)
                merged.table_refs.append(table)

        merged.metadata["workspace_collections"] = workspace_collections
        merged.metadata["retrieved_chunk_count"] = len(merged.chunks)
        return merged

    def build(
        self,
        result: RetrievalResult | None,
        *,
        max_chunks: int = 5,
        max_chars: int = 7000,
        include_images: bool = True,
        include_tables: bool = True,
    ) -> ContextBuildResult:
        if result is None or not result.chunks or max_chunks <= 0 or max_chars <= 0:
            return ContextBuildResult(text="")

        selected_chunks = self._select_chunks(
            result.chunks,
            max_chunks=max_chunks,
            max_chars=max_chars,
        )
        selected_citations = self._collect_citations(selected_chunks)
        selected_images = self._collect_images(
            result.image_refs,
            selected_chunks,
            include_images=include_images,
        )
        selected_tables = self._collect_tables(
            result.table_refs,
            selected_chunks,
            include_tables=include_tables,
        )
        image_display_map = self._build_image_display_map(selected_images)

        text = self._format_context(
            chunks=selected_chunks,
            selected_tables=selected_tables,
            image_display_map=image_display_map,
            include_images=include_images,
            include_tables=include_tables,
            max_chars=max_chars,
        )
        return ContextBuildResult(
            text=text,
            chunks=selected_chunks,
            citations=selected_citations,
            images=selected_images,
            tables=selected_tables,
            image_display_map=image_display_map,
            metadata={
                "max_chunks": max_chunks,
                "max_chars": max_chars,
                "used_chunk_ids": [chunk.chunk_id for chunk in selected_chunks],
            },
        )

    def _select_chunks(
        self,
        chunks: list[RetrievedChunk],
        *,
        max_chunks: int,
        max_chars: int,
    ) -> list[RetrievedChunk]:
        ranked_chunks = sorted(
            enumerate(chunks),
            key=lambda item: (-item[1].score, item[0]),
        )

        selected: list[RetrievedChunk] = []
        used_chars = 0
        for _, chunk in ranked_chunks:
            if len(selected) >= max_chunks:
                break

            approx_length = len(chunk.title) + len(chunk.content) + 160
            if selected and used_chars + approx_length > max_chars:
                continue
            if not selected and approx_length > max_chars:
                selected.append(self._truncate_chunk(chunk, max_chars))
                break

            selected.append(chunk)
            used_chars += approx_length

        return selected

    def _collect_citations(self, chunks: list[RetrievedChunk]) -> list[Citation]:
        citations: list[Citation] = []
        seen: set[tuple[str, str, int | None, tuple[str, ...]]] = set()
        for chunk in chunks:
            citation = chunk.citation
            key = (
                citation.document_id,
                citation.document_name,
                citation.page_no,
                tuple(citation.heading_path),
            )
            if key in seen:
                continue
            seen.add(key)
            citations.append(citation)
        return citations

    def _collect_images(
        self,
        images: list[RetrievedImage],
        chunks: list[RetrievedChunk],
        *,
        include_images: bool,
    ) -> list[RetrievedImage]:
        if not include_images:
            return []

        needed_keys: set[tuple[str, str]] = set()
        for chunk in chunks:
            for image_ref in chunk.image_refs:
                image_id = str(image_ref).strip()
                if image_id:
                    needed_keys.add((chunk.document_id, image_id))

        selected_images: list[RetrievedImage] = []
        seen: set[tuple[str, str]] = set()
        for image in images:
            key = (
                str(image.metadata.get("document_id", "")).strip(),
                image.image_id,
            )
            if needed_keys and key not in needed_keys:
                continue
            if key in seen:
                continue
            seen.add(key)
            selected_images.append(image)

        return selected_images

    def _collect_tables(
        self,
        tables: list[ParsedTable],
        chunks: list[RetrievedChunk],
        *,
        include_tables: bool,
    ) -> list[ParsedTable]:
        if not include_tables:
            return []

        needed_keys: set[tuple[str, str]] = set()
        for chunk in chunks:
            for table_ref in chunk.table_refs:
                table_id = str(table_ref).strip()
                if table_id:
                    needed_keys.add((chunk.document_id, table_id))

        selected_tables: list[ParsedTable] = []
        seen: set[tuple[str, str]] = set()
        for table in tables:
            key = (
                str(table.metadata.get("document_id", "")).strip(),
                table.table_id,
            )
            if needed_keys and key not in needed_keys:
                continue
            if key in seen:
                continue
            seen.add(key)
            selected_tables.append(table)

        return selected_tables

    def _build_image_display_map(
        self,
        images: list[RetrievedImage],
    ) -> dict[tuple[str, str], str]:
        return {
            (
                str(image.metadata.get("document_id", "")).strip(),
                image.image_id,
            ): f"IMG_{index}"
            for index, image in enumerate(images, start=1)
        }

    def _format_context(
        self,
        *,
        chunks: list[RetrievedChunk],
        selected_tables: list[ParsedTable],
        image_display_map: dict[tuple[str, str], str],
        include_images: bool,
        include_tables: bool,
        max_chars: int,
    ) -> str:
        if not chunks:
            return ""

        lines: list[str] = []
        remaining = max_chars

        for chunk_index, chunk in enumerate(chunks, start=1):
            block = self._format_chunk_block(
                chunk_index=chunk_index,
                chunk=chunk,
                selected_tables=selected_tables,
                image_display_map=image_display_map,
                include_images=include_images,
                include_tables=include_tables,
            )
            if not block:
                continue
            if len(block) > remaining:
                block = block[: max(0, remaining - 1)].rstrip() + "…"
            if not block.strip():
                break
            lines.append(block)
            remaining -= len(block) + 2
            if remaining <= 0:
                break

        return "\n\n".join(lines).strip()

    def _format_chunk_block(
        self,
        *,
        chunk_index: int,
        chunk: RetrievedChunk,
        selected_tables: list[ParsedTable],
        image_display_map: dict[tuple[str, str], str],
        include_images: bool,
        include_tables: bool,
    ) -> str:
        citation = chunk.citation.format()
        title = chunk.title.strip() or "Không có tiêu đề"
        content = chunk.content.strip() or "Không có nội dung"

        if chunk.chunk_type is ChunkType.IMAGE:
            image_ref = next((ref for ref in chunk.image_refs if ref.strip()), "")
            image_display_id = image_display_map.get(
                (chunk.document_id, image_ref),
                f"IMG_{chunk_index}",
            )
            return "\n".join(
                [
                    f"[ẢNH {chunk_index} - ID: {image_display_id}]",
                    f"Tiêu đề: {title}",
                    f"Nguồn: {citation}",
                    f"Mô tả/Tóm tắt: {content}",
                ]
            ).strip()

        lines = [
            f"### CHUNK {chunk_index}",
            f"**Nguồn:** {citation}",
            f"**Loại:** {chunk.chunk_type.value}",
            f"**Tiêu đề:** {title}",
            "",
            "**Nội dung:**",
            content,
        ]

        if include_images:
            related_images = []
            for image_ref in chunk.image_refs:
                key = (chunk.document_id, str(image_ref).strip())
                display_id = image_display_map.get(key)
                if display_id:
                    related_images.append(display_id)
            if related_images:
                lines.extend(["", f"**Ảnh liên quan:** {', '.join(related_images)}"])

        if include_tables and chunk.table_refs:
            related_tables = [
                table.table_id
                for table in selected_tables
                if str(table.metadata.get("document_id", "")).strip() == chunk.document_id
                and table.table_id in chunk.table_refs
            ]
            if related_tables:
                lines.extend(["", f"**Bảng liên quan:** {', '.join(related_tables)}"])

        return "\n".join(lines).strip()

    def _truncate_chunk(
        self,
        chunk: RetrievedChunk,
        max_chars: int,
    ) -> RetrievedChunk:
        available = max(120, max_chars - len(chunk.title) - 160)
        truncated_content = chunk.content[:available].rstrip()
        if len(truncated_content) < len(chunk.content):
            truncated_content += "…"
        return RetrievedChunk(
            point_id=chunk.point_id,
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            document_name=chunk.document_name,
            chunk_type=chunk.chunk_type,
            content=truncated_content,
            title=chunk.title,
            score=chunk.score,
            page_no=chunk.page_no,
            heading_path=list(chunk.heading_path),
            image_refs=list(chunk.image_refs),
            table_refs=list(chunk.table_refs),
            source_file=chunk.source_file,
            metadata=dict(chunk.metadata),
        )
