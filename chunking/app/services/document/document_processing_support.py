from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
import json
import logging
from pathlib import Path
import shutil
from time import perf_counter
from typing import Any, Awaitable, Callable, TypeVar

from app.domain import ParsedChunk, ParsedDocument, ParsedImage, ParsedTable

logger = logging.getLogger(__name__)
T = TypeVar("T")


@dataclass(slots=True)
class StoredDocumentPaths:
    source_path: Path
    output_path: Path
    asset_dir: Path


def prepare_storage(
    *,
    upload_root: Path,
    processing_root: Path,
    workspace_id: str,
    document_id: str,
    original_filename: str,
    source_path: str,
) -> StoredDocumentPaths:
    extension = Path(original_filename).suffix.lower()
    upload_dir = upload_root / workspace_id / document_id
    processing_dir = processing_root / workspace_id / document_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    processing_dir.mkdir(parents=True, exist_ok=True)

    stored_source = upload_dir / f"source{extension}"
    shutil.copy2(source_path, stored_source)

    return StoredDocumentPaths(
        source_path=stored_source,
        output_path=processing_dir / "parsed.json",
        asset_dir=processing_dir,
    )


def persist_sanitized_parse_output(parsed_document: ParsedDocument, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(parsed_document.to_legacy_result(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def chunk_text(chunk: ParsedChunk) -> str:
    title = chunk.title.strip()
    content = chunk.content.strip()
    return f"{title}. {content}" if title else content


def serialize_image_asset(image: ParsedImage) -> dict[str, Any]:
    return {
        "image_id": image.image_id,
        "page_no": image.page_no,
        "file_path": image.file_path,
        "title": image.title,
        "caption": image.caption,
        "width": image.width,
        "height": image.height,
        "mime_type": image.mime_type,
        "metadata": dict(image.metadata),
    }


def serialize_table_asset(table: ParsedTable) -> dict[str, Any]:
    return {
        "table_id": table.table_id,
        "page_no": table.page_no,
        "content_markdown": table.content_markdown,
        "caption": table.caption,
        "metadata": dict(table.metadata),
    }


def run_phase(
    phase_timings_ms: dict[str, int],
    phase_name: str,
    func: Callable[[], T],
) -> T:
    started = perf_counter()
    result = func()
    elapsed = int((perf_counter() - started) * 1000)
    phase_timings_ms[phase_name] = elapsed
    logger.info("Processing phase completed: %s=%sms", phase_name, elapsed)
    return result


async def run_phase_async(
    phase_timings_ms: dict[str, int],
    phase_name: str,
    func: Callable[[], Awaitable[T]],
) -> T:
    started = perf_counter()
    result = await func()
    elapsed = int((perf_counter() - started) * 1000)
    phase_timings_ms[phase_name] = elapsed
    logger.info("Processing phase completed: %s=%sms", phase_name, elapsed)
    return result


def batched(items: list[ParsedChunk], batch_size: int):
    iterator = iter(items)
    while True:
        batch = list(islice(iterator, batch_size))
        if not batch:
            break
        yield batch
