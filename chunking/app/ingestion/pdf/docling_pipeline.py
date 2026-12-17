from __future__ import annotations

import base64
import hashlib
import json
import logging
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import fitz

from app.core.config import settings
from app.ingestion.docx_pipeline import summarize_image_with_vllm

logger = logging.getLogger(__name__)

try:
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling_core.types.doc.document import PictureItem, SectionHeaderItem, TableItem, TextItem, TitleItem

    DOCLING_AVAILABLE = True
except ImportError:
    DOCLING_AVAILABLE = False


def _normalize_text(text: str) -> str:
    lines = [line.strip() for line in text.replace("\r\n", "\n").splitlines()]
    compact = "\n".join(line for line in lines if line)
    return compact.strip()


def _page_numbers_from_item(item: Any) -> list[int]:
    page_numbers: set[int] = set()
    for prov in getattr(item, "prov", []) or []:
        page_no = getattr(prov, "page_no", None)
        if isinstance(page_no, int) and page_no > 0:
            page_numbers.add(page_no)
    return sorted(page_numbers)


def _make_metadata(
    *,
    page_numbers: list[int],
    heading_path: list[str],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "headings": list(heading_path),
        "page_numbers": list(page_numbers),
        "page": page_numbers[0] if page_numbers else None,
        "page_start": page_numbers[0] if page_numbers else None,
        "page_end": page_numbers[-1] if page_numbers else None,
    }
    if extra:
        metadata.update(extra)
    return metadata


def _heading_title(heading_path: list[str], default_title: str) -> str:
    if heading_path:
        return heading_path[-1]
    return default_title


def _pdf_has_text_layer(pdf_path: str) -> bool:
    try:
        with fitz.open(pdf_path) as doc:
            sample_pages = min(len(doc), 3)
            extracted_chars = 0
            for page_index in range(sample_pages):
                extracted_chars += len(doc[page_index].get_text("text").strip())
        return extracted_chars > 50
    except Exception:
        return False


def _flush_text_buffer(
    chunks: list[dict[str, Any]],
    *,
    content_parts: list[str],
    heading_path: list[str],
    page_numbers: set[int],
    document_title: str,
) -> None:
    content = "\n\n".join(part for part in content_parts if part).strip()
    if not content:
        return

    chunk_id = len(chunks)
    page_list = sorted(page_numbers)
    chunks.append(
        {
            "chunk_id": chunk_id,
            "type": "text",
            "title": _heading_title(heading_path, document_title),
            "content": content,
            "metadata": _make_metadata(
                page_numbers=page_list,
                heading_path=heading_path,
            ),
        }
    )


def _write_output(output_path: str, result: dict[str, Any]) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


def _serialize_image(image: Any) -> tuple[bytes, str, int, int]:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    image_bytes = buffer.getvalue()
    width, height = image.size
    return image_bytes, "png", width, height


def create_chunks_from_pdf_with_docling(
    pdf_path: str,
    output_path: str,
    min_text_length: int = 100,
) -> dict[str, Any]:
    if not DOCLING_AVAILABLE:
        raise ImportError("Docling is not installed in the current Python environment.")

    source_path = Path(pdf_path)
    document_title = source_path.stem
    overall_start = time.perf_counter()
    has_text_layer = _pdf_has_text_layer(pdf_path)

    logger.info(
        "Starting Docling PDF parse: %s (has_text_layer=%s)",
        source_path.name,
        has_text_layer,
    )
    pdf_options = PdfPipelineOptions(
        do_ocr=not has_text_layer,
        force_backend_text=has_text_layer,
        do_table_structure=True,
        generate_page_images=True,
        generate_picture_images=True,
        generate_parsed_pages=False,
        document_timeout=180.0,
    )
    logger.info(
        "Docling PDF options: do_ocr=%s force_backend_text=%s do_table_structure=%s generate_page_images=%s generate_picture_images=%s timeout=%ss",
        pdf_options.do_ocr,
        pdf_options.force_backend_text,
        pdf_options.do_table_structure,
        pdf_options.generate_page_images,
        pdf_options.generate_picture_images,
        pdf_options.document_timeout,
    )
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pdf_options,
            )
        }
    )
    convert_start = time.perf_counter()
    logger.info("Docling convert start: %s", source_path)
    conversion = converter.convert(pdf_path)
    convert_elapsed = time.perf_counter() - convert_start
    doc = conversion.document
    logger.info(
        "Docling convert done: status=%s pages=%s elapsed=%.2fs",
        getattr(conversion, "status", "unknown"),
        len(getattr(doc, "pages", {}) or {}),
        convert_elapsed,
    )

    chunks: list[dict[str, Any]] = []
    current_heading_by_level: dict[int, str] = {}
    text_buffer: list[str] = []
    text_pages: set[int] = set()
    max_chars = max(int(settings.TEXT_CHUNK_MAX_CHARS), min_text_length)

    pdf_filename = source_path.stem
    asset_dir = Path(output_path).parent / f"images_{pdf_filename}"
    image_index = 0
    table_index = 0
    seen_image_hashes: set[str] = set()
    item_count = 0
    text_item_count = 0
    table_item_count = 0
    picture_item_count = 0
    flush_count = 0

    def current_heading_path() -> list[str]:
        return [current_heading_by_level[level] for level in sorted(current_heading_by_level)]

    def flush() -> None:
        nonlocal text_buffer, text_pages, flush_count
        before = len(chunks)
        _flush_text_buffer(
            chunks,
            content_parts=text_buffer,
            heading_path=current_heading_path(),
            page_numbers=text_pages,
            document_title=document_title,
        )
        if len(chunks) > before:
            flush_count += 1
            chunk = chunks[-1]
            logger.info(
                "Flushed text chunk #%s: title=%r pages=%s chars=%s",
                chunk["chunk_id"],
                chunk["title"],
                chunk["metadata"].get("page_numbers", []),
                len(chunk["content"]),
            )
        text_buffer = []
        text_pages = set()

    iterate_start = time.perf_counter()
    for item, _level in doc.iterate_items(with_groups=True, traverse_pictures=True):
        item_count += 1
        if item_count % 100 == 0:
            logger.info(
                "Docling iterate progress: items=%s chunks=%s text_items=%s table_items=%s picture_items=%s",
                item_count,
                len(chunks),
                text_item_count,
                table_item_count,
                picture_item_count,
            )

        if isinstance(item, TitleItem):
            flush()
            current_heading_by_level.clear()
            title_text = _normalize_text(item.text)
            if title_text:
                logger.info("Detected title: %r", title_text)
                current_heading_by_level[0] = title_text
            continue

        if isinstance(item, SectionHeaderItem):
            flush()
            shadowed = [level for level in current_heading_by_level if level >= item.level]
            for level in shadowed:
                current_heading_by_level.pop(level, None)
            header_text = _normalize_text(item.text)
            if header_text:
                logger.info("Detected section header L%s: %r", int(item.level), header_text)
                current_heading_by_level[int(item.level)] = header_text
            continue

        if isinstance(item, TableItem):
            table_item_count += 1
            flush()
            table_markdown = item.export_to_markdown(doc=doc).strip()
            if not table_markdown:
                logger.info("Skipped empty table item")
                continue
            page_numbers = _page_numbers_from_item(item)
            caption = _normalize_text(item.caption_text(doc))
            table_index += 1
            logger.info(
                "Extracted table #%s: pages=%s caption=%r chars=%s",
                table_index,
                page_numbers,
                caption,
                len(table_markdown),
            )
            chunks.append(
                {
                    "chunk_id": len(chunks),
                    "type": "table",
                    "title": caption or f"Bảng {table_index}",
                    "content": table_markdown,
                    "metadata": _make_metadata(
                        page_numbers=page_numbers,
                        heading_path=current_heading_path(),
                        extra={
                            "caption": caption,
                            "table_number": table_index,
                        },
                    ),
                }
            )
            continue

        if isinstance(item, PictureItem):
            picture_item_count += 1
            flush()
            caption = _normalize_text(item.caption_text(doc))
            page_numbers = _page_numbers_from_item(item)
            image = item.get_image(doc)
            image_path = ""
            width = 0
            height = 0
            image_link = ""
            base64_str = ""
            image_hash = ""
            image_summary = ""
            filename = ""
            if image is not None:
                asset_dir.mkdir(parents=True, exist_ok=True)
                image_bytes, image_format, width, height = _serialize_image(image)
                image_hash = hashlib.md5(image_bytes).hexdigest()
                if image_hash in seen_image_hashes:
                    logger.info("Skipped duplicate image: pages=%s caption=%r hash=%s", page_numbers, caption, image_hash)
                    continue
                seen_image_hashes.add(image_hash)

                image_index += 1
                filename = f"image_{image_index:03d}.{image_format}"
                image_output = asset_dir / filename
                image_output.write_bytes(image_bytes)
                image_path = str(image_output)
                image_link = f"images_{pdf_filename}/{filename}"
                base64_str = base64.b64encode(image_bytes).decode("utf-8")
                logger.info(
                    "Extracted image #%s: pages=%s caption=%r size=%sx%s path=%s",
                    image_index,
                    page_numbers,
                    caption,
                    width,
                    height,
                    image_output,
                )
                image_summary = summarize_image_with_vllm(image_bytes)
                logger.info("Created image summary for %s", filename)
            else:
                logger.info(
                    "Picture item without crop image: pages=%s caption=%r",
                    page_numbers,
                    caption,
                )

            if caption or image_path:
                image_title = caption or f"Hình ảnh: {filename}"
                chunks.append(
                    {
                        "chunk_id": len(chunks),
                        "type": "image",
                        "title": image_title,
                        "content": image_summary or caption or "Image content (summary unavailable)",
                        "metadata": _make_metadata(
                            page_numbers=page_numbers,
                            heading_path=current_heading_path(),
                            extra={
                                "filename": Path(image_path).name if image_path else "",
                                "image_link": image_link,
                                "width": width,
                                "height": height,
                                "format": "png" if image_path else "",
                                "base64": base64_str,
                                "hash": image_hash,
                            },
                        ),
                    }
                )
            continue

        if isinstance(item, TextItem):
            text_item_count += 1
            label = str(getattr(item, "label", ""))
            if label.endswith("PAGE_HEADER") or label.endswith("PAGE_FOOTER") or label.endswith("CAPTION"):
                continue

            text = _normalize_text(getattr(item, "text", ""))
            if not text:
                continue

            item_pages = _page_numbers_from_item(item)
            current_len = sum(len(part) for part in text_buffer)
            if text_buffer and current_len >= max_chars:
                flush()

            text_buffer.append(text)
            text_pages.update(item_pages)

            if sum(len(part) for part in text_buffer) >= max_chars:
                flush()

    flush()
    logger.info(
        "Docling iterate done: items=%s text_items=%s table_items=%s picture_items=%s flushes=%s elapsed=%.2fs",
        item_count,
        text_item_count,
        table_item_count,
        picture_item_count,
        flush_count,
        time.perf_counter() - iterate_start,
    )

    if min_text_length > 0:
        merge_start = time.perf_counter()
        merged_chunks: list[dict[str, Any]] = []
        for chunk in chunks:
            if (
                merged_chunks
                and chunk["type"] == "text"
                and merged_chunks[-1]["type"] == "text"
                and len(merged_chunks[-1]["content"]) < min_text_length
                and merged_chunks[-1]["metadata"].get("headings") == chunk["metadata"].get("headings")
            ):
                merged_chunks[-1]["content"] = (
                    merged_chunks[-1]["content"].rstrip() + "\n\n" + chunk["content"].lstrip()
                )
                prev_pages = set(merged_chunks[-1]["metadata"].get("page_numbers") or [])
                new_pages = set(chunk["metadata"].get("page_numbers") or [])
                all_pages = sorted(prev_pages | new_pages)
                merged_chunks[-1]["metadata"]["page_numbers"] = all_pages
                merged_chunks[-1]["metadata"]["page"] = all_pages[0] if all_pages else None
                merged_chunks[-1]["metadata"]["page_start"] = all_pages[0] if all_pages else None
                merged_chunks[-1]["metadata"]["page_end"] = all_pages[-1] if all_pages else None
            else:
                merged_chunks.append(chunk)
        chunks = merged_chunks
        logger.info(
            "Docling merge done: total_chunks=%s elapsed=%.2fs",
            len(chunks),
            time.perf_counter() - merge_start,
        )

    for chunk_id, chunk in enumerate(chunks):
        chunk["chunk_id"] = chunk_id

    result = {
        "pdf_file": pdf_path,
        "total_chunks": len(chunks),
        "chunks_by_type": {
            "text": sum(1 for chunk in chunks if chunk["type"] == "text"),
            "table": sum(1 for chunk in chunks if chunk["type"] == "table"),
            "image": sum(1 for chunk in chunks if chunk["type"] == "image"),
        },
        "chunks": chunks,
    }
    _write_output(output_path, result)
    logger.info(
        "Docling PDF parse complete: %s chunks (%s text / %s table / %s image) total_elapsed=%.2fs output=%s",
        result["total_chunks"],
        result["chunks_by_type"]["text"],
        result["chunks_by_type"]["table"],
        result["chunks_by_type"]["image"],
        time.perf_counter() - overall_start,
        output_path,
    )
    return result
