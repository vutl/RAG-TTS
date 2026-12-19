import argparse
import asyncio
import logging
import json
import re
import base64
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional
from io import BytesIO
from docx import Document
from docx.oxml.text.paragraph import CT_P
from docx.oxml.table import CT_Tbl
from docx.table import Table
from docx.text.paragraph import Paragraph
from PIL import Image as PILImage
import openai
from openai import AsyncOpenAI

from app.core.config import settings
from app.ingestion.docx_tables import (
    chunk_table_rows_by_section,
    table_rows_to_markdown,
)
from app.ingestion.heuristics import find_table_title_from_previous_elements
from app.utils.text_processing import (
    is_failed_image_summary,
    is_metadata_line,
    is_table_of_contents_section,
    is_valid_heading,
    extract_heading_number,
    merge_short_sections,
    split_long_chunk_by_numbered_items,
    find_image_caption
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

MAX_LENGTH_TOKENS = 4096
ESTIMATED_CHARS_PER_TOKEN = 3

def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return len(text) // ESTIMATED_CHARS_PER_TOKEN


def _table_to_rows(table: Table) -> list[list[str]]:
    return [[cell.text for cell in row.cells] for row in table.rows]


def table_to_markdown(table: Table) -> str:
    """Chuyển bảng Word sang Markdown."""
    return table_rows_to_markdown(_table_to_rows(table))

def chunk_table_by_section(table: Table, main_title: str) -> List[Dict[str, Any]]:
    return chunk_table_rows_by_section(_table_to_rows(table), main_title)

def find_table_title_from_previous_paragraph(elements: list, table_index: int) -> Optional[str]:
    primitive_elements = []
    for elem_type, elem in elements:
        primitive_elements.append(
            (
                elem_type,
                elem.text if elem_type == "paragraph" else None,
            )
        )
    return find_table_title_from_previous_elements(primitive_elements, table_index)

def extract_tables_from_docx(doc_path: str) -> List[Dict[str, Any]]:
    """Trích xuất tất cả bảng từ DOCX với tự động phát hiện tên bảng."""
    logger.info("Bắt đầu trích xuất bảng...")
    doc = Document(doc_path)
    tables_data = []
    table_index = 0
    
    # Tạo danh sách các elements (paragraph và table) theo thứ tự
    elements = []
    for element in doc.element.body:
        if isinstance(element, CT_P):
            para = Paragraph(element, doc)
            elements.append(('paragraph', para))
        elif isinstance(element, CT_Tbl):
            table = Table(element, doc)
            elements.append(('table', table))
    
    # Duyệt qua các elements để tìm bảng
    for idx, (elem_type, elem) in enumerate(elements):
        if elem_type == 'table':
            table_index += 1
            markdown_content = table_to_markdown(elem)
            
            if markdown_content:
                # Tìm tên bảng từ paragraph trước đó
                title = find_table_title_from_previous_paragraph(elements, idx)
                
                # Nếu không tìm thấy, dùng tên mặc định
                if not title:
                    title = f"Bảng {table_index}"
                    logger.info(f"  Bảng {table_index}: Không tìm thấy tên, dùng tên mặc định")
                else:
                    logger.info(f"  Bảng {table_index}: Tìm thấy tên '{title}'")
                
                tables_data.append({
                    'title': title,
                    'markdown': markdown_content,
                    'table_number': table_index,
                    'table_object': elem
                })
    
    logger.info(f"Hoàn thành trích xuất {len(tables_data)} bảng")
    return tables_data

def get_image_rids(paragraph: Paragraph) -> List[str]:
    """Lấy relationship IDs của ảnh trong paragraph."""
    rids = []
    for run in paragraph.runs:
        blips = run._element.xpath('.//a:blip')
        for blip in blips:
            embed = blip.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed')
            if embed:
                rids.append(embed)
    return rids

def summarize_image_with_vllm(image_data: bytes) -> str:
    """Tóm tắt nội dung ảnh bằng vLLM vision."""
    try:
        prompt = """Nhiệm vụ:
Bạn là một hệ thống mô tả và tóm tắt hình ảnh chuyên nghiệp. Hãy phân tích bức ảnh được cung cấp và tạo một bản tóm tắt chi tiết, có cấu trúc, mang tính mô tả ngữ nghĩa cao, giúp người khác có thể truy vấn hoặc tìm kiếm thông tin chính xác từ ảnh này về sau.

Yêu cầu:

Không chỉ mô tả trực quan, mà cần ghi rõ các thực thể, vật thể, văn bản trong ảnh, vị trí, hành động, bối cảnh, màu sắc, phong cách, mối quan hệ giữa các đối tượng, v.v.

Chia nội dung theo cấu trúc sau:
- Tóm tắt tổng quan: Nêu ngắn gọn nội dung chính của ảnh (1–2 câu).
- Chi tiết nội dung: Liệt kê chi tiết các yếu tố quan trọng: người, vật, văn bản, hành động, không gian, màu sắc, ánh sáng, cảm xúc, ngữ cảnh,...
- Mục đích/ngữ cảnh khả dĩ: Dự đoán mục đích hoặc ngữ cảnh có thể của ảnh (ví dụ: ảnh quảng cáo, ảnh tài liệu, ảnh chụp sản phẩm, ảnh họp báo, ảnh trang tài liệu PDF, ảnh bảng dữ liệu, ảnh hóa đơn,...).
- Từ khóa tìm kiếm đề xuất: Gợi ý 10–15 từ khóa tách rời, mô tả chính xác nội dung ảnh.
- Diễn đạt bằng tiếng Việt tự nhiên, chi tiết và chính xác.
- Nếu có chữ trong ảnh, hãy trích nguyên văn nội dung văn bản (OCR cơ bản) và ghi vào phần “Chi tiết nội dung”.
- Nếu ảnh có bảng, sơ đồ hoặc biểu đồ, hãy mô tả cấu trúc bảng hoặc ý nghĩa biểu đồ.
"""
        client = openai.OpenAI(
            base_url=settings.VLLM_API_URL,
            api_key=settings.VLLM_API_KEY
        )
        base64_image = base64.b64encode(image_data).decode("utf-8")
        response = client.chat.completions.create(
            model=settings.VLLM_MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
                        },
                    ],
                }
            ],
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            max_tokens=1024
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logger.warning(f"Không thể tóm tắt ảnh với vLLM: {e}")
        return "Image content (summary unavailable)"


async def get_image_summary_from_vllm_async(image_data: bytes) -> str:
    """Gửi ảnh DOCX đến vLLM API bất đồng bộ để lấy summary."""
    try:
        prompt = """Nhiệm vụ:
Bạn là một hệ thống mô tả và tóm tắt hình ảnh chuyên nghiệp. Hãy phân tích bức ảnh được cung cấp và tạo một bản tóm tắt chi tiết, có cấu trúc, mang tính mô tả ngữ nghĩa cao, giúp người khác có thể truy vấn hoặc tìm kiếm thông tin chính xác từ ảnh này về sau.

Yêu cầu:

Không chỉ mô tả trực quan, mà cần ghi rõ các thực thể, vật thể, văn bản trong ảnh, vị trí, hành động, bối cảnh, màu sắc, phong cách, mối quan hệ giữa các đối tượng, v.v.

Chia nội dung theo cấu trúc sau:
- Tóm tắt tổng quan: Nêu ngắn gọn nội dung chính của ảnh (1-2 câu).
- Chi tiết nội dung: Liệt kê chi tiết các yếu tố quan trọng: người, vật, văn bản, hành động, không gian, màu sắc, ánh sáng, cảm xúc, ngữ cảnh,...
- Mục đích/ngữ cảnh khả dĩ: Dự đoán mục đích hoặc ngữ cảnh có thể của ảnh.
- Từ khóa tìm kiếm đề xuất: Gợi ý 10-15 từ khóa tách rời, mô tả chính xác nội dung ảnh.
- Diễn đạt bằng tiếng Việt tự nhiên, chi tiết và chính xác.
- Nếu có chữ trong ảnh, hãy trích nguyên văn nội dung văn bản.
- Nếu ảnh có bảng, sơ đồ hoặc biểu đồ, hãy mô tả cấu trúc bảng hoặc ý nghĩa biểu đồ.
"""
        client = AsyncOpenAI(
            base_url=settings.VLLM_API_URL,
            api_key=settings.VLLM_API_KEY,
        )
        base64_image = base64.b64encode(image_data).decode("utf-8")
        response = await client.chat.completions.create(
            model=settings.VLLM_MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                        },
                    ],
                }
            ],
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            max_tokens=1024,
        )
        summary = response.choices[0].message.content.strip()
        logger.info("    ✓ Đã tạo summary ảnh DOCX bằng vLLM (Async)")
        return summary
    except Exception as e:
        logger.warning(f"Không thể tóm tắt ảnh DOCX với vLLM async: {e}")
        return "Image content (summary unavailable)"


async def extract_images_from_docx(doc_path: str, output_path: str) -> List[Dict[str, Any]]:
    """Trích xuất tất cả ảnh từ DOCX với base64, summary và tự động tìm caption làm title."""
    logger.info("Bắt đầu trích xuất ảnh...")
    doc = Document(doc_path)
    images_data = []
    image_counter = 0
    seen_hashes = set()
    
    output_path_obj = Path(output_path)
    docx_filename = Path(doc_path).stem
    images_dir = output_path_obj.parent / f"images_{docx_filename}"
    images_dir.mkdir(parents=True, exist_ok=True)
    
    image_map = {}
    for rel in doc.part.rels.values():
        if "image" in rel.target_ref:
            image_data = rel.target_part.blob
            image_map[rel.rId] = image_data

    elements = []
    for element in doc.element.body:
        if isinstance(element, CT_P):
            elements.append(('paragraph', Paragraph(element, doc)))
        elif isinstance(element, CT_Tbl):
            elements.append(('table', Table(element, doc)))
    
    for idx, (elem_type, elem) in enumerate(elements):
        if elem_type == 'paragraph':
            rids = get_image_rids(elem)
            
            if rids:
                # Tìm caption chung cho tất cả ảnh trong paragraph này
                caption = find_image_caption(elements, idx)
                
                for rid in rids:
                    if rid in image_map:
                        image_data = image_map.pop(rid) # Dùng pop để tránh xử lý lại ảnh đã có caption
                        img_hash = hashlib.md5(image_data).hexdigest()
                        if img_hash in seen_hashes:
                            logger.info("   Bỏ qua ảnh DOCX trùng lặp (hash=%s)", img_hash)
                            continue
                        seen_hashes.add(img_hash)
                        image_counter += 1
                        
                        base64_str = base64.b64encode(image_data).decode('utf-8')
                        
                        ext_map = {
                            b'\xff\xd8\xff': 'jpeg', b'\x89PNG': 'png',
                            b'GIF89a': 'gif', b'GIF87a': 'gif', b'BM': 'bmp'
                        }
                        image_format = 'png'
                        for signature, fmt in ext_map.items():
                            if image_data.startswith(signature):
                                image_format = fmt
                                break
                        
                        try:
                            img_obj = PILImage.open(BytesIO(image_data))
                            width, height = img_obj.size
                        except:
                            width, height = 0, 0
                        
                        filename = f"image_{image_counter:03d}.{image_format}"
                        image_path = images_dir / filename
                        with open(image_path, 'wb') as f:
                            f.write(image_data)

                        # Sử dụng caption tìm được, nếu không có thì dùng tên file mặc định
                        image_title = caption if caption else f"Hình ảnh: {filename}"
                        logger.info(f"   Đã trích xuất ảnh {filename} với title: '{image_title}'")

                        images_data.append({
                            'title': image_title,
                            'filename': filename,
                            'path': str(image_path),
                            'base64': base64_str,
                            'summary': "",
                            'format': image_format,
                            'width': width,
                            'height': height,
                            'hash': img_hash
                        })

    if images_data:
        concurrency = max(1, int(getattr(settings, "OCR_PAGE_CONCURRENCY", 2) or 2))
        semaphore = asyncio.Semaphore(concurrency)

        async def _summarize(image_meta: Dict[str, Any]) -> str:
            async with semaphore:
                return await get_image_summary_from_vllm_async(
                    base64.b64decode(image_meta["base64"])
                )

        summaries = await asyncio.gather(*(_summarize(image_meta) for image_meta in images_data))
        for image_meta, summary in zip(images_data, summaries):
            image_meta["summary"] = summary

    logger.info(f"Hoàn thành trích xuất {len(images_data)} ảnh vào {images_dir.absolute()}")
    return images_data

def extract_text_chunks_from_docx(doc_path: str, min_length: int = 200) -> List[Dict[str, Any]]:
    """Trích xuất text chunks theo headings từ DOCX"""
    logger.info("Bắt đầu trích xuất text chunks...")
    doc = Document(doc_path)
    
    all_text_elements = []
    
    for element in doc.element.body:
        if isinstance(element, CT_P):
            paragraph = Paragraph(element, doc)
            text = paragraph.text.strip()
            
            if not text:
                continue
            
            if get_image_rids(paragraph):
                continue
            
            is_heading_style = paragraph.style.name.startswith('Heading')
            
            all_text_elements.append({
                'text': text,
                'is_heading_style': is_heading_style
            })
        
        elif isinstance(element, CT_Tbl):
            continue
    
    if not all_text_elements:
        logger.warning("Không tìm thấy text nào!")
        return []
    
    sections = []
    current_heading = None
    current_content = []
    current_heading_num = None
    
    for elem in all_text_elements:
        is_heading = elem['is_heading_style'] or is_valid_heading(elem['text'])
        
        if is_heading:
            if current_heading is not None:
                filtered_content = [line for line in current_content if not extract_heading_number(line) and not is_metadata_line(line)]
                sections.append({
                    'type': 'text',
                    'heading': current_heading,
                    'heading_number': current_heading_num,
                    'content': '\n'.join(filtered_content).strip()
                })
            
            current_heading = elem['text']
            current_heading_num = extract_heading_number(elem['text'])
            current_content = []
        else:
            if current_heading is not None:
                current_content.append(elem['text'])
    
    if current_heading is not None:
        filtered_content = [line for line in current_content if not extract_heading_number(line) and not is_metadata_line(line)]
        sections.append({
            'type': 'text',
            'heading': current_heading,
            'heading_number': current_heading_num,
            'content': '\n'.join(filtered_content).strip()
        })
    
    sections = [s for s in sections if s['content'] or len(s['heading']) > 0]
    logger.info(f"Đã phát hiện {len(sections)} sections")
    
    sections_before = len(sections)
    sections = [s for s in sections if not is_table_of_contents_section(s['heading'], s['content'])]
    if len(sections) < sections_before:
        logger.info(f"Đã loại bỏ {sections_before - len(sections)} section(s) thuộc mục lục")
    
    merged_by_heading = []
    heading_map = {}
    
    for section in sections:
        heading = section['heading']
        if heading in heading_map:
            idx = heading_map[heading]
            merged_by_heading[idx]['content'] += '\n\n' + section['content'] if merged_by_heading[idx]['content'] else section['content']
        else:
            heading_map[heading] = len(merged_by_heading)
            merged_by_heading.append(section)
    
    sections = merged_by_heading
    logger.info(f"Sau khi gộp heading giống nhau: {len(sections)} sections")
    
    sections = merge_short_sections(sections, min_length)
    logger.info(f"Sau khi gộp sections ngắn: {len(sections)} sections")
    
    sections_before = len(sections)
    sections = [s for s in sections if not is_table_of_contents_section(s['heading'], s['content'])]
    if len(sections) < sections_before:
        logger.info(f"✓ Đã loại bỏ thêm {sections_before - len(sections)} section(s) thuộc mục lục sau khi gộp")
    
    return sections

async def create_chunks_from_docx(
    doc_path: str,
    output_path: str,
    min_text_length: int = 200
) -> Dict[str, Any]:
    logger.info(f"=" * 80)
    logger.info(f"BẮT ĐẦU PIPELINE CHUNKING DOCX: {doc_path}")
    logger.info(f"=" * 80)
    
    all_chunks = []
    source_filename = str(Path(doc_path).name)

    logger.info("\n[1/3] TRÍCH XUẤT BẢNG...")
    tables_info = extract_tables_from_docx(doc_path)
    table_chunks_to_add = []

    for table_data in tables_info:
        full_table_markdown = table_data['markdown']
        token_count = estimate_tokens(full_table_markdown)
        
        if token_count > MAX_LENGTH_TOKENS:
            logger.info(f"  Bảng '{table_data['title']}' quá dài ({token_count} > {MAX_LENGTH_TOKENS}), tiến hành chia theo section.")
            sub_chunks_data = chunk_table_by_section(table_data['table_object'], table_data['title'])
            
            if not sub_chunks_data:
                table_chunks_to_add.append({
                    'type': 'table', 'title': table_data['title'], 'content': full_table_markdown,
                    'metadata': {'source_file': source_filename, 'table_number': table_data['table_number'], 'split_strategy': 'none_fallback'}
                })
            else:
                for sub_chunk in sub_chunks_data:
                    table_chunks_to_add.append({
                        'type': 'table', 'title': sub_chunk['title'], 'content': sub_chunk['content'],
                        'metadata': {
                            'source_file': source_filename, 'table_number': table_data['table_number'],
                            'section_id': sub_chunk['metadata']['section_id'],
                            'section_name': sub_chunk['metadata']['section_name'], 'split_strategy': 'by_section'
                        }
                    })
        else:
            logger.info(f"  Bảng '{table_data['title']}' đủ ngắn ({token_count} tokens), giữ nguyên.")
            table_chunks_to_add.append({
                'type': 'table', 'title': table_data['title'], 'content': full_table_markdown,
                'metadata': {'source_file': source_filename, 'table_number': table_data['table_number'], 'split_strategy': 'full_table'}
            })

    for chunk in table_chunks_to_add:
        chunk['chunk_id'] = len(all_chunks) + 1
        all_chunks.append(chunk)
    
    logger.info(f"✓ Đã tạo {len(table_chunks_to_add)} chunks từ bảng")
    
    logger.info("\n[2/3] TRÍCH XUẤT ẢNH...")
    images = await extract_images_from_docx(doc_path, output_path)
    
    docx_filename = Path(doc_path).stem
    for img in images:
        if is_failed_image_summary(img.get('summary')):
            logger.warning("Bỏ qua ảnh %s: không tạo được summary", img.get('filename'))
            continue
        chunk = {
          'chunk_id': len(all_chunks) + 1, 'type': 'image', 'title': img.get('title', f"Hình ảnh: {img['filename']}"),
          'content': img.get('summary', '[Không có summary]'),
            'metadata': {
                'source_file': source_filename, 'filename': img['filename'],
                'width': img['width'], 'height': img['height'], 'format': img['format'],
                'image_link': f"images_{docx_filename}/{img['filename']}",
                'image_path': img.get('path', ''),
                'base64': img['base64'], 'hash': img['hash']
            }
        }
        all_chunks.append(chunk)
    
    total_images = len([c for c in all_chunks if c['type'] == 'image'])
    logger.info(f"✓ Đã tạo {total_images} chunks từ ảnh")
    
    logger.info("\n[3/3] TRÍCH XUẤT TEXT THEO HEADINGS...")
    sections = extract_text_chunks_from_docx(doc_path, min_text_length)
    
    text_chunks_before_split = []
    for section in sections:
        full_content = f"{section['heading']}\n\n{section['content']}" if section['content'].strip() else section['heading']
        text_chunks_before_split.append({
            'chunk_id': None, 'type': 'text', 'title': section['heading'], 'content': full_content,
            'metadata': {'source_file': source_filename, 'length': len(full_content)}
        })
    
    logger.info(f"✓ Đã tạo {len(text_chunks_before_split)} chunks từ text")
    
    logger.info("\n🔍 Kiểm tra và chia nhỏ các chunks dài...")
    text_chunks_after_split = []
    for chunk in text_chunks_before_split:
        sub_chunks = split_long_chunk_by_numbered_items(chunk, max_chunk_size=4000, min_sub_chunk_size=1000)
        text_chunks_after_split.extend(sub_chunks)
    
    if len(text_chunks_after_split) > len(text_chunks_before_split):
        logger.info(f"✂️  Đã chia từ {len(text_chunks_before_split)} → {len(text_chunks_after_split)} chunks")
    
    for chunk in text_chunks_after_split:
        chunk['chunk_id'] = len(all_chunks) + 1
        all_chunks.append(chunk)
    
    logger.info(f"✓ Tổng cộng {len(text_chunks_after_split)} text chunks sau khi chia nhỏ")
    
    result = {
        'docx_file': str(Path(doc_path).name),
        'total_chunks': len(all_chunks),
        'chunks_by_type': {
            'table': len([c for c in all_chunks if c['type'] == 'table']),
            'image': len([c for c in all_chunks if c['type'] == 'image']),
            'text': len([c for c in all_chunks if c['type'] == 'text'])
        },
        'chunks': all_chunks
    }
    
    output_path_obj = Path(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    logger.info(f"\n{'=' * 80}")
    logger.info(f"✓ HOÀN TẤT PIPELINE!")
    logger.info(f"{'=' * 80}")
    logger.info(f"Tổng số chunks: {result['total_chunks']}")
    logger.info(f"  - Bảng: {result['chunks_by_type']['table']}")
    logger.info(f"  - Ảnh: {result['chunks_by_type']['image']}")
    logger.info(f"  - Text: {result['chunks_by_type']['text']}")
    logger.info(f"\nĐã lưu kết quả vào: {output_path_obj.absolute()}")
    logger.info(f"{'=' * 80}\n")
    
    return result

def main():
    parser = argparse.ArgumentParser(description='Trích xuất và chunk hóa nội dung từ file DOCX')
    parser.add_argument('-i', '--input', required=True, help='Đường dẫn file DOCX input')
    parser.add_argument('-o', '--output', required=True, help='Đường dẫn file JSON output')
    parser.add_argument('--min-length', type=int, default=100, help='Độ dài tối thiểu của text chunk (mặc định: 100)')
    
    args = parser.parse_args()

    asyncio.run(
        create_chunks_from_docx(
            doc_path=args.input,
            output_path=args.output,
            min_text_length=args.min_length
        )
    )

if __name__ == '__main__':
    main()
