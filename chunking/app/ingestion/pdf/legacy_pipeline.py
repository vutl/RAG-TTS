import argparse
import logging
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional

import fitz

from app.ingestion.pdf.analyzer import PDFPageAnalyzer, HeadingDetector
from app.ingestion.pdf.image_extractor import (
    extract_images_from_page,
    detect_table_regions,
    is_text_in_table,
    is_text_in_header_footer
)
from app.ingestion.pdf.table_extractor import TABLE_EXTRACTION_AVAILABLE, extract_tables_from_pdf

from app.utils.text_processing import (
    is_failed_image_summary,
    is_metadata_line,
    is_table_of_contents_section,
    extract_heading_number,
    merge_short_sections,
    split_long_chunk_by_numbered_items,
    remove_consecutive_duplicates
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

import asyncio


def extract_headings_and_text(pdf_path: str, doc: Optional[fitz.Document] = None) -> List[Dict[str, Any]]:
    """Trích xuất text từ PDF, phân tách theo headings."""
    logger.info("Bắt đầu trích xuất text và phân tách theo headings...")

    should_close = False
    if doc is None:
        doc = fitz.open(pdf_path)
        should_close = True

    pages_data = []
    for page_num, page in enumerate(doc):
        text_blocks = page.get_text("blocks")
        pages_data.append({
            'page_num': page_num + 1,
            'height': page.rect.height,
            'blocks': text_blocks
        })

    analyzer = PDFPageAnalyzer(pages_data)
    all_text_elements = []

    for page_num, page in enumerate(doc):
        page_index = page_num + 1
        text_blocks = page.get_text("blocks")
        page_height = page.rect.height

        header_bottom, footer_top = analyzer.get_header_footer_bounds(text_blocks, page_height)
        # Table text is skipped here only when it is extracted as a table chunk.
        table_bboxes = detect_table_regions(page) if TABLE_EXTRACTION_AVAILABLE else []

        dict_text = page.get_text("dict")
        blocks = dict_text.get("blocks", [])

        for block in blocks:
            if block.get("type") != 0:
                continue

            block_bbox = (block["bbox"][0], block["bbox"][1], block["bbox"][2], block["bbox"][3])

            if is_text_in_header_footer(block_bbox, header_bottom, footer_top) or is_text_in_table(block_bbox, table_bboxes):
                continue

            for line in block.get("lines", []):
                line_text = ""
                max_font_size = 0
                for span in line.get("spans", []):
                    text = span.get("text", "").strip()
                    if text:
                        line_text += text + " "
                        max_font_size = max(max_font_size, span.get("size", 0))

                line_text = line_text.strip()
                if line_text:
                    all_text_elements.append({
                        'page': page_index,
                        'text': line_text,
                        'font_size': max_font_size,
                        'y': block_bbox[1]
                    })

    if should_close:
        doc.close()

    if not all_text_elements:
        logger.warning("Không tìm thấy text nào!")
        return []

    detector = HeadingDetector(all_text_elements)
    sections = []
    current_heading = None
    current_content = []
    current_page_start = None
    current_page_end = None

    for elem in all_text_elements:
        text = elem['text'].strip()
        is_heading = detector.is_heading(text, elem['font_size'])

        if is_heading:
            if current_heading is not None:
                filtered_content = [
                    line for line in remove_consecutive_duplicates(current_content)
                    if not extract_heading_number(line)
                    and not is_metadata_line(line, detector.line_frequency, detector.total_lines)
                ]

                sections.append({
                    'type': 'text',
                    'heading': current_heading,
                    'content': '\n'.join(filtered_content).strip(),
                    'page_start': current_page_start,
                    'page_end': current_page_end
                })

            current_heading = elem['text']
            current_content = []
            current_page_start = elem['page']
            current_page_end = elem['page']
        elif current_heading is None:
            # Text before the first detected heading (a preamble, or a whole document whose
            # headings the detector misses) used to be dropped. Open a section with it instead.
            current_heading = elem['text']
            current_content = []
            current_page_start = elem['page']
            current_page_end = elem['page']
        else:
            current_content.append(elem['text'])
            current_page_end = elem['page']

    if current_heading is not None:
        filtered_content = [
            line for line in remove_consecutive_duplicates(current_content)
            if not extract_heading_number(line)
            and not is_metadata_line(line, detector.line_frequency, detector.total_lines)
        ]
        sections.append({
            'type': 'text',
            'heading': current_heading,
            'content': '\n'.join(filtered_content).strip(),
            'page_start': current_page_start,
            'page_end': current_page_end
        })

    return [section for section in sections if section['content'] or len(section['heading']) > 0]


async def create_chunks_from_pdf(
    pdf_path: str,
    output_path: str = "chunks_output.json",
    min_text_length: int = 200
) -> Dict[str, Any]:
    """Pipeline chính cho PDF có text layer."""
    logger.info("=" * 80)
    logger.info("🚀 BẮT ĐẦU PIPELINE CHUNKING (OPTIMIZED): %s", pdf_path)
    logger.info("=" * 80)

    all_chunks = []
    source_filename = str(Path(pdf_path).name)

    with fitz.open(pdf_path) as doc:
        logger.info("\n[1/3] TRÍCH XUẤT BẢNG...")
        tables = extract_tables_from_pdf(pdf_path, doc=doc)

        for table in tables:
            all_chunks.append({
                'chunk_id': len(all_chunks) + 1,
                'type': 'table',
                'title': table['title'],
                'content': table['markdown'],
                'metadata': {
                    'source_file': source_filename,
                    'page': table['page'],
                    'pages': table.get('pages', str(table['page'])),
                    'table_number': table['table_number'],
                    'bbox': table.get('bbox')
                }
            })

        logger.info("✓ Đã tạo %s chunks từ bảng", len(tables))

        logger.info("\n[2/3] TRÍCH XUẤT ẢNH (ASYNC PARALLEL)...")
        output_path_obj = Path(output_path)
        pdf_filename = Path(pdf_path).stem
        images_dir = output_path_obj.parent / f"images_{pdf_filename}"
        images_dir.mkdir(parents=True, exist_ok=True)
        seen_image_hashes = set()

        image_tasks = []
        for page_num, page in enumerate(doc):
            image_tasks.append(extract_images_from_page(
                page, page_num + 1, images_dir, seen_image_hashes
            ))

        image_results = await asyncio.gather(*image_tasks)

        skipped_images = 0
        for images_info, _ in image_results:
            for img in images_info:
                if is_failed_image_summary(img.get('summary')):
                    skipped_images += 1
                    continue
                all_chunks.append({
                    'chunk_id': len(all_chunks) + 1,
                    'type': 'image',
                    'title': f"Hình ảnh: {img['filename']}",
                    'content': img.get('summary', '[Không có summary]'),
                    'metadata': {
                        'source_file': source_filename,
                        'filename': img['filename'],
                        'page': img['page'],
                        'image_link': f"images_{pdf_filename}/{img['filename']}",
                        'base64': img['base64'],
                        'hash': img['hash']
                    }
                })

        logger.info("✓ Đã tạo %s chunks từ ảnh", len([c for c in all_chunks if c['type'] == 'image']))
        if skipped_images:
            logger.warning("Bỏ qua %s ảnh không tạo được summary (không index thông báo lỗi)", skipped_images)

        logger.info("\n[3/3] TRÍCH XUẤT TEXT THEO HEADINGS...")
        sections = extract_headings_and_text(pdf_path, doc=doc)

    sections = [section for section in sections if not is_table_of_contents_section(section['heading'], section['content'])]
    sections = merge_short_sections(sections, min_text_length)

    for section in sections:
        full_content = section['heading']
        if section['content'].strip():
            full_content = f"{section['heading']}\n\n{section['content']}"

        chunk = {
            'chunk_id': len(all_chunks) + 1,
            'type': 'text',
            'title': section['heading'],
            'content': full_content,
            'metadata': {
                'source_file': source_filename,
                'page_start': section['page_start'],
                'page_end': section['page_end'],
                'length': len(full_content)
            }
        }

        sub_chunks = split_long_chunk_by_numbered_items(chunk, max_chunk_size=4000, min_sub_chunk_size=1000)
        for sub_chunk in sub_chunks:
            sub_chunk['chunk_id'] = len(all_chunks) + 1
            all_chunks.append(sub_chunk)

    result = {
        'pdf_file': source_filename,
        'total_chunks': len(all_chunks),
        'chunks_by_type': {
            'table': len([chunk for chunk in all_chunks if chunk['type'] == 'table']),
            'image': len([chunk for chunk in all_chunks if chunk['type'] == 'image']),
            'text': len([chunk for chunk in all_chunks if chunk['type'] == 'text'])
        },
        'chunks': all_chunks
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    logger.info("✓ HOÀN TẤT! Đã lưu %s chunks vào %s", len(all_chunks), output_path)
    return result


async def main():
    parser = argparse.ArgumentParser(description="Pipeline chunking PDF (Optimized)")
    parser.add_argument("--input", "-i", required=True, help="PDF input path")
    parser.add_argument("--output", "-o", default="chunks_output.json", help="JSON output path")
    parser.add_argument("--min-text-length", type=int, default=1000, help="Min text length")

    args = parser.parse_args()

    if not Path(args.input).exists():
        logger.error("File không tồn tại: %s", args.input)
        return

    await create_chunks_from_pdf(
        args.input, args.output, args.min_text_length
    )


if __name__ == "__main__":
    asyncio.run(main())
