import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any, Set
import fitz  # PyMuPDF
import io
import hashlib
import base64
from PIL import Image
from openai import AsyncOpenAI

from app.core.config import settings

from app.utils.header_detector import (
    analyze_page_blocks,
    detect_header_footer_regions,
    is_text_in_header_footer
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def detect_table_regions(page: fitz.Page) -> List[tuple]:
    """Phát hiện các vùng chứa bảng trên trang, loại trừ các vùng chứa ảnh (sơ đồ)."""
    table_bboxes = []
    
    try:
        # Lấy danh sách ảnh trên trang để loại trừ
        image_list = page.get_images(full=True)
        image_rects = []
        
        for img_index, img in enumerate(image_list):
            try:
                xref = img[0]
                img_rects = page.get_image_rects(xref)
                if img_rects:
                    for rect in img_rects:
                        # Mở rộng vùng ảnh một chút để bao gồm cả text trong sơ đồ
                        margin = 10
                        expanded_rect = (
                            rect.x0 - margin,
                            rect.y0 - margin, 
                            rect.x1 + margin,
                            rect.y1 + margin
                        )
                        image_rects.append(expanded_rect)
            except:
                continue
        
        # Sử dụng find_tables để phát hiện bảng
        tables = page.find_tables()
        for table in tables:
            if table.bbox:
                # Kiểm tra xem table bbox có chứa ảnh không
                contains_image = False
                tx0, ty0, tx1, ty1 = table.bbox
                
                for img_rect in image_rects:
                    ix0, iy0, ix1, iy1 = img_rect
                    
                    # Kiểm tra overlap: nếu table và image overlap đáng kể thì đây là sơ đồ
                    overlap_x = max(0, min(tx1, ix1) - max(tx0, ix0))
                    overlap_y = max(0, min(ty1, iy1) - max(ty0, iy0))
                    overlap_area = overlap_x * overlap_y
                    
                    img_area = (ix1 - ix0) * (iy1 - iy0)
                    
                    # Nếu overlap > 30% diện tích ảnh, coi như table này chứa sơ đồ/ảnh
                    if img_area > 0 and overlap_area / img_area > 0.3:
                        contains_image = True
                        logger.debug(f"    Table tại {table.bbox} chứa ảnh/sơ đồ, bỏ qua")
                        break
                
                # Chỉ thêm vào danh sách nếu không chứa ảnh
                if not contains_image:
                    table_bboxes.append(table.bbox)
                    logger.debug(f"    Phát hiện bảng thật tại: {table.bbox}")
                    
    except Exception as e:
        logger.warning(f"    Lỗi khi phát hiện bảng: {e}")
    
    return table_bboxes


def is_text_in_table(text_bbox: tuple, table_bboxes: List[tuple], margin: float = 5) -> bool:
    """Kiểm tra xem text block có nằm trong vùng bảng không."""
    x0, y0, x1, y1 = text_bbox
    
    for table_bbox in table_bboxes:
        tx0, ty0, tx1, ty1 = table_bbox
        tx0 -= margin
        ty0 -= margin
        tx1 += margin
        ty1 += margin
        
        if not (x1 < tx0 or x0 > tx1 or y1 < ty0 or y0 > ty1):
            return True
    
    return False


def is_image_caption(text: str) -> bool:
    """Kiểm tra xem text có phải là tiêu đề/caption của ảnh không."""
    import re
    text_lower = text.lower().strip()
    
    patterns = [
        r'^(hình|figure|fig\.?|image|img\.?)\s*\d+',  # Hình 1.5, Figure 2, Fig. 3
        r'^(bảng|table|tbl\.?)\s*\d+',  # Bảng 1, Table 2
        r'^(sơ đồ|diagram|chart)\s*\d*',  # Sơ đồ 1, Diagram
        r'^(biểu đồ|graph)\s*\d*',  # Biểu đồ 1
    ]
    
    for pattern in patterns:
        if re.match(pattern, text_lower):
            return True
    
    return False


def extract_text_from_page(page: fitz.Page, table_bboxes: List[tuple], images_positions: List[tuple], header_bottom: float, footer_top: float) -> str:
    """Trích xuất text từ trang, bỏ qua các text trong bảng, header, footer và chèn link ảnh."""
    text_blocks = page.get_text("blocks")
    elements = []
    
    for block in text_blocks:
        if len(block) < 5:
            continue
            
        x0, y0, x1, y1, text = block[:5]
        text_bbox = (x0, y0, x1, y1)
        
        if is_text_in_header_footer(text_bbox, header_bottom, footer_top):
            logger.debug(f"    Bỏ qua text trong header/footer: {text[:50]}...")
            continue
        
        if is_text_in_table(text_bbox, table_bboxes):
            logger.debug(f"    Bỏ qua text trong bảng: {text[:50]}...")
            continue
        
        clean_text = text.strip()
        if clean_text:
            elements.append({
                'type': 'text',
                'y': y0,
                'content': clean_text
            })
    
    for img_bbox, filename, width, height in images_positions:
        y0 = img_bbox.y0 if hasattr(img_bbox, 'y0') else img_bbox[1]
        image_link = f"📷 **[Hình ảnh: {filename}]** (Kích thước: {width}x{height}px)\n   → Xem ảnh: images/{filename}"
        
        elements.append({
            'type': 'image',
            'y': y0,
            'content': image_link,
            'filename': filename
        })
    
    elements.sort(key=lambda x: x['y'])
    
    # Ghép tiêu đề với ảnh gần nhất
    i = 0
    while i < len(elements):
        elem = elements[i]
        
        if elem['type'] == 'text' and is_image_caption(elem['content']):
            caption_text = elem['content']
            
            for j in range(i + 1, min(i + 6, len(elements))):
                next_elem = elements[j]
                
                if next_elem['type'] == 'image':
                    combined_content = f"{caption_text}\n\n{next_elem['content']}"
                    elements[i]['content'] = combined_content
                    elements[i]['type'] = 'text_with_image'
                    elements[j]['_to_remove'] = True
                    break
                
                elif next_elem['type'] == 'text':
                    break
        
        i += 1
    
    elements = [e for e in elements if not e.get('_to_remove', False)]
    
    result = []
    for elem in elements:
        result.append(elem['content'])
    
    return "\n\n".join(result)


def get_image_hash(image_bytes: bytes) -> str:
    """Tính toán hash của ảnh để phát hiện ảnh trùng lặp."""
    return hashlib.md5(image_bytes).hexdigest()


def encode_image_to_base64(image_bytes: bytes) -> str:
    """Mã hóa ảnh thành base64 string."""
    return base64.b64encode(image_bytes).decode('utf-8')

async def get_image_summary_from_vllm_async(image_bytes: bytes) -> str:
    """Gửi ảnh đến vLLM API bất đồng bộ để lấy summary."""
    try:
        client = AsyncOpenAI(
            base_url=settings.VLLM_API_URL,
            api_key=settings.VLLM_API_KEY
        )
        base64_image = base64.b64encode(image_bytes).decode('utf-8')

        prompt = """Nhiệm vụ:
Bạn là một hệ thống mô tả và tóm tắt hình ảnh chuyên nghiệp. Hãy phân tích bức ảnh được cung cấp và tạo một bản tóm tắt chi tiết, mang tính mô tả ngữ nghĩa cao.

Yêu cầu:
- Tóm tắt tổng quan nội dung chính.
- Liệt kê chi tiết các thực thể, văn bản (OCR), bối cảnh.
- Mục đích/ngữ cảnh của ảnh.
- Từ khóa tìm kiếm đề xuất (10-15 từ).
- Ngôn ngữ: Tiếng Việt.
"""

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
            extra_body={
                "chat_template_kwargs": {
                    "enable_thinking": False
                }
            },
            max_tokens=1024
        )
        
        summary = response.choices[0].message.content.strip()
        logger.info(f"    ✓ Đã tạo summary từ vLLM (Async)")
        return summary
        
    except Exception as e:
        logger.warning(f"    ✗ Lỗi khi gọi vLLM API (Async): {e}")
        return f"[Lỗi khi tạo summary: {str(e)}]"


async def extract_images_from_page(
    page: fitz.Page,
    page_num: int,
    output_dir: Path,
    seen_hashes: Set[str]
) -> tuple[List[Dict[str, Any]], List[tuple]]:
    """Trích xuất ảnh từ trang, xử lý bất đồng bộ cho vLLM summary."""
    images_info = []
    images_positions = []
    image_list = page.get_images(full=True)
    saved_count = 0
    current_y_offset = 0
    
    # Chuẩn bị danh sách các task để chạy song song
    summary_tasks = []
    temp_images_data = []

    for img_index, img in enumerate(image_list):
        try:
            xref = img[0]
            base_image = page.parent.extract_image(xref)
            image_bytes = base_image["image"]
            image_ext = base_image["ext"]
            
            image_hash = get_image_hash(image_bytes)
            
            if image_hash in seen_hashes:
                continue
            
            seen_hashes.add(image_hash)
            saved_count += 1
            
            image_filename = f"page_{page_num:03d}_image_{saved_count:02d}.{image_ext}"
            image_path = output_dir / image_filename
            
            with open(image_path, "wb") as img_file:
                img_file.write(image_bytes)
            
            try:
                pil_image = Image.open(io.BytesIO(image_bytes))
                width, height = pil_image.size
            except Exception:
                width, height = 0, 0
            
            img_rects = page.get_image_rects(xref)
            img_bbox = img_rects[0] if img_rects else None
            
            if not img_bbox:
                # Tạo FakeRect nếu không lấy được tọa độ thực
                class FakeRect:
                    def __init__(self, x, y, w, h):
                        self.x0, self.y0, self.x1, self.y1 = x, y, x+w, y+h
                img_bbox = FakeRect(0, current_y_offset, width, current_y_offset + height)
                current_y_offset += height + 50

            images_positions.append((img_bbox, image_filename, width, height))
            base64_str = encode_image_to_base64(image_bytes)
            
            img_data = {
                'filename': image_filename,
                'path': str(image_path),
                'page': page_num,
                'width': width,
                'height': height,
                'format': image_ext,
                'hash': image_hash,
                'base64': base64_str,
                'summary': ""
            }
            temp_images_data.append(img_data)
            summary_tasks.append(get_image_summary_from_vllm_async(image_bytes))
            
        except Exception as e:
            logger.warning(f"    ✗ Lỗi khi trích xuất ảnh {img_index + 1}: {e}")

    # Thực thi các task song song
    if summary_tasks:
        import asyncio
        # Giới hạn concurrency để tránh overload host vLLM nếu cần
        semaphore = asyncio.Semaphore(10)
        async def sem_task(task):
            async with semaphore:
                return await task
        
        summaries = await asyncio.gather(*(sem_task(t) for t in summary_tasks))
        for i, summary in enumerate(summaries):
            temp_images_data[i]['summary'] = summary

    return temp_images_data, images_positions
    
    if saved_count < len(image_list):
        logger.info(f"    → Đã bỏ qua {len(image_list) - saved_count} ảnh trùng lặp")
    
    return images_info, images_positions


async def extract_pdf_content(pdf_path: str, output_dir: str = "output") -> Dict[str, Any]:
    """Trích xuất text và ảnh từ file PDF, bỏ qua các bảng và tạo summary ảnh bằng vLLM."""
    logger.info(f"Bắt đầu trích xuất nội dung từ file: {pdf_path}")
    logger.info("🤖 Chế độ vLLM Vision đã BẬT - sẽ tạo summary cho từng ảnh")
    
    output_path = Path(output_dir)
    # Tạo tên thư mục ảnh dựa vào tên file PDF: images_<tên_file>
    pdf_filename = Path(pdf_path).stem
    images_dir = output_path / f"images_{pdf_filename}"
    images_dir.mkdir(parents=True, exist_ok=True)
    
    doc = fitz.open(pdf_path)
    
    all_text = []
    all_images = []
    total_tables_skipped = 0
    total_pages = len(doc)
    seen_image_hashes = set()
    
    logger.info("Đang phân tích header/footer patterns qua toàn bộ tài liệu...")
    pages_data = []
    for page_num, page in enumerate(doc):
        text_blocks = page.get_text("blocks")
        pages_data.append({
            'page_num': page_num + 1,
            'height': page.rect.height,
            'blocks': text_blocks
        })
    
    header_patterns, footer_patterns = analyze_page_blocks(pages_data)
    logger.info(f"  → Tìm thấy {len(header_patterns)} header patterns và {len(footer_patterns)} footer patterns")
    
    for page_num, page in enumerate(doc):
        page_index = page_num + 1
        logger.info(f"Đang xử lý trang {page_index}/{total_pages}...")
        
        text_blocks = page.get_text("blocks")
        page_height = page.rect.height
        
        header_bottom, footer_top = detect_header_footer_regions(
            text_blocks, 
            page_height,
            header_patterns,
            footer_patterns
        )
        
        table_bboxes = detect_table_regions(page)
        if table_bboxes:
            logger.info(f"  → Phát hiện {len(table_bboxes)} bảng, sẽ bỏ qua text trong bảng")
            total_tables_skipped += len(table_bboxes)
        
        images_info, images_positions = await extract_images_from_page(
            page, page_index, images_dir, seen_image_hashes
        )
        all_images.extend(images_info)
        
        page_text = extract_text_from_page(page, table_bboxes, images_positions, header_bottom, footer_top)
        if page_text:
            all_text.append(f"{'='*80}\n")
            all_text.append(f"TRANG {page_index}\n")
            all_text.append(f"{'='*80}\n\n")
            all_text.append(page_text)
            all_text.append("\n\n")
            logger.info(f"  ✓ Trích xuất text: {len(page_text)} ký tự")
    
    doc.close()
    
    result = {
        'total_pages': total_pages,
        'total_text_length': sum(len(t) for t in all_text),
        'total_images': len(all_images),
        'total_tables_skipped': total_tables_skipped,
        'text_content': "".join(all_text),
        'images': all_images,
        'output_dir': str(output_path)
    }
    
    logger.info(f"\nHoàn tất trích xuất:")
    logger.info(f"  - Tổng số trang: {result['total_pages']}")
    logger.info(f"  - Tổng số ký tự text: {result['total_text_length']}")
    logger.info(f"  - Tổng số ảnh: {result['total_images']}")
    logger.info(f"  - Tổng số bảng đã bỏ qua: {result['total_tables_skipped']}")
    
    return result


def save_text_to_file(text: str, output_path: Path):
    """Lưu text đã trích xuất vào file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("# NỘI DUNG TEXT TRÍCH XUẤT TỪ PDF\n\n")
        f.write("(Đã bỏ qua các text nằm trong bảng, header, footer)\n\n")
        f.write("="*80 + "\n\n")
        f.write(text)
    
    logger.info(f"Đã lưu text vào file: {output_path}")


def save_text_to_markdown(text: str, output_path: Path):
    """Lưu text đã trích xuất vào file Markdown với link ảnh có thể click."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    import re
    
    markdown_text = re.sub(
        r'→ Xem ảnh: (images/[^\s\n]+)',
        r'→ [Xem ảnh](\1)',
        text
    )
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("# NỘI DUNG TEXT TRÍCH XUẤT TỪ PDF\n\n")
        f.write("_(Đã bỏ qua các text nằm trong bảng, header, footer)_\n\n")
        f.write("---\n\n")
        f.write(markdown_text)
    
    logger.info(f"Đã lưu text vào file Markdown: {output_path}")


def save_images_metadata_to_json(images: List[Dict[str, Any]], output_path: Path):
    """Lưu metadata của ảnh (bao gồm base64 và summary) vào file JSON."""
    import json
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(images, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Đã lưu metadata ảnh vào file JSON: {output_path}")


def save_images_info_to_file(images: List[Dict[str, Any]], output_path: Path):
    """Lưu thông tin các ảnh đã trích xuất vào file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("# DANH SÁCH ÁNH TRÍCH XUẤT\n\n")
        f.write("="*80 + "\n\n")
        
        for idx, img in enumerate(images, 1):
            f.write(f"## Ảnh {idx}\n\n")
            f.write(f"- **Tên file:** {img['filename']}\n")
            f.write(f"- **Trang:** {img['page']}\n")
            f.write(f"- **Kích thước:** {img['width']}x{img['height']} px\n")
            f.write(f"- **Định dạng:** {img['format']}\n")
            f.write(f"- **Đường dẫn:** `{img['path']}`\n")
            
            if img.get('summary'):
                f.write(f"\n### 🤖 vLLM Summary:\n")
                f.write(f"{img['summary']}\n")
            
            f.write("\n" + "-"*80 + "\n\n")
    
    logger.info(f"Đã lưu thông tin ảnh vào file: {output_path}")


async def main():
    """Chạy script từ command line."""
    parser = argparse.ArgumentParser(
        description="Trích xuất text và ảnh từ file PDF (bỏ qua bảng)"
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Đường dẫn đến file PDF input"
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        default="output",
        help="Thư mục để lưu kết quả (mặc định: output)"
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"File không tồn tại: {args.input}")
        return
    
    result = await extract_pdf_content(args.input, args.output_dir)
    
    output_path = Path(args.output_dir)
    text_output_file = output_path / "extracted_text.txt"
    save_text_to_file(result['text_content'], text_output_file)
    
    markdown_output_file = output_path / "extracted_text.md"
    save_text_to_markdown(result['text_content'], markdown_output_file)
    
    if result['images']:
        images_info_file = output_path / "images_info.txt"
        save_images_info_to_file(result['images'], images_info_file)
        
        # Lưu metadata JSON (bao gồm base64 và summary)
        metadata_file = output_path / "images_metadata.json"
        save_images_metadata_to_json(result['images'], metadata_file)
    
    print("\n" + "="*80)
    print("✓ HOÀN TẤT TRÍCH XUẤT!")
    print("="*80)
    print(f"Tổng số trang đã xử lý: {result['total_pages']}")
    print(f"Tổng số ký tự text: {result['total_text_length']:,}")
    print(f"Tổng số ảnh: {result['total_images']}")
    print(f"Tổng số bảng đã bỏ qua: {result['total_tables_skipped']}")
    print(f"\nKết quả đã được lưu tại: {output_path.absolute()}")
    print(f"  - Text (TXT): {text_output_file.name}")
    print(f"  - Text (Markdown): {markdown_output_file.name} ← Click vào link ảnh trong file này!")
    if result['images']:
        print(f"  - Ảnh: thư mục images/ ({result['total_images']} ảnh)")
        print(f"  - Thông tin ảnh: images_info.txt")
        print(f"  - Metadata JSON: images_metadata.json (base64 + summary)")
        print(f"  🤖 Đã tạo summary bằng vLLM cho {result['total_images']} ảnh")
    print("="*80 + "\n")


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
