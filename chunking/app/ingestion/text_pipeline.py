from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from app.core.config import settings

logger = logging.getLogger(__name__)


def read_text_file(input_path: str) -> str:
    encodings = ["utf-8", "utf-8-sig", "latin-1"]
    last_error = None
    for encoding in encodings:
        try:
            return Path(input_path).read_text(encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise UnicodeDecodeError(
        "text",
        b"",
        0,
        1,
        f"Unable to decode text file {input_path}: {last_error}",
    )


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\ufeff", "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text_into_chunks(text: str, *, max_chars: int | None = None, overlap: int | None = None) -> list[str]:
    max_chars = max_chars or settings.TEXT_CHUNK_MAX_CHARS
    overlap = overlap or settings.TEXT_CHUNK_OVERLAP_CHARS

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not paragraphs:
        return []

    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        candidate = paragraph if not current else f"{current}\n\n{paragraph}"
        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            chunks.append(current)

        if len(paragraph) <= max_chars:
            current = paragraph
            continue

        start = 0
        while start < len(paragraph):
            end = min(start + max_chars, len(paragraph))
            chunks.append(paragraph[start:end].strip())
            if end >= len(paragraph):
                break
            start = max(end - overlap, start + 1)
        current = ""

    if current:
        chunks.append(current)

    return [chunk for chunk in chunks if chunk]


def create_chunks_from_text(
    input_path: str,
    output_path: str,
    *,
    min_text_length: int = 100,
) -> dict[str, Any]:
    logger.info("================================================================================")
    logger.info("BẮT ĐẦU PIPELINE CHUNKING TEXT: %s", input_path)
    logger.info("================================================================================")

    source_filename = Path(input_path).name
    raw_text = read_text_file(input_path)
    normalized_text = normalize_text(raw_text)

    chunks = []
    for index, chunk_text in enumerate(
        split_text_into_chunks(normalized_text), start=1
    ):
        if len(chunk_text) < min_text_length and index != 1:
            continue
        title = chunk_text.splitlines()[0][:120].strip()
        chunks.append(
            {
                "chunk_id": index,
                "type": "text",
                "title": title,
                "content": chunk_text,
                "metadata": {
                    "source_file": source_filename,
                    "length": len(chunk_text),
                },
            }
        )

    result = {
        "doc_file": source_filename,
        "total_chunks": len(chunks),
        "chunks_by_type": {
            "text": len(chunks),
            "table": 0,
            "image": 0,
        },
        "chunks": chunks,
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("✓ HOÀN TẤT! Đã lưu %s chunks vào %s", len(chunks), output_path)
    return result
