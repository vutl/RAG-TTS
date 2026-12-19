import re
from typing import List, Dict, Any, Optional
from collections import Counter

def find_image_caption(elements: list, image_para_index: int) -> Optional[str]:

    next_index = image_para_index + 1
    if next_index < len(elements):
        elem_type, elem = elements[next_index]
        if elem_type == 'paragraph':
            text = elem.text.strip()
            if 0 < len(text) < 300:
                match = re.match(r'^(hình|fig|figure|ảnh|sơ đồ|biểu đồ)\s*\d*[:.\-–]?\s*.*$', text, re.IGNORECASE)
                if match:
                    return text
    return None

def calculate_line_frequency(lines: List[str]) -> tuple[Dict[str, int], int]:

    stripped_lines = [line.strip() for line in lines if line.strip()]
    frequency = Counter(stripped_lines)
    return dict(frequency), len(stripped_lines)


def is_metadata_line(line: str, line_frequency: Dict[str, int] = None, total_lines: int = 0) -> bool:
    
    line_stripped = line.strip()
    
    if len(line_stripped) < 3:
        return True
    
    if re.match(r'^\d+\s*$', line_stripped):
        return True
    
    if re.search(r'\.{3,}', line_stripped):
        return True
    
    if line_frequency and total_lines > 0:
        freq = line_frequency.get(line_stripped, 0)
        if freq >= 3 and (freq / total_lines) > 0.01:
            if len(line_stripped) < 150:
                return True
    
    return False


def remove_consecutive_duplicates(lines: list) -> list:
    
    if not lines:
        return []
    
    result = [lines[0]]
    for line in lines[1:]:
        if line != result[-1]:
            result.append(line)
    
    return result

def is_table_of_contents_section(heading: str, content: str) -> bool:
    heading_lower = heading.lower().strip()
    content_lower = content.lower()
    toc_keywords = ['mục lục', 'table of contents', 'contents', 'mụclục']
    if any(keyword in heading_lower for keyword in toc_keywords):
        return True
    if re.search(r'\.{3,}.*\d+$', heading):
        return True
    lines = content.split('\n')
    non_empty_lines = [line.strip() for line in lines if line.strip()]
    if len(non_empty_lines) == 0:
        return False
    dots_count = 0
    page_number_count = 0
    for line in non_empty_lines:
        if re.search(r'\.{5,}', line):
            dots_count += 1
        if re.search(r'\s+\d{1,3}$', line):
            page_number_count += 1
    if len(non_empty_lines) >= 2 and dots_count / len(non_empty_lines) > 0.3:
        return True
    if len(non_empty_lines) >= 3 and page_number_count / len(non_empty_lines) > 0.4:
        return True
    heading_pattern_count = 0
    for line in non_empty_lines:
        line_stripped = line.strip()
        if re.match(r'^\d+(?:\.\d+)*\s+', line_stripped):
            heading_pattern_count += 1
    if len(non_empty_lines) >= 5 and heading_pattern_count / len(non_empty_lines) > 0.6:
        return True
    return False

# Vietnamese legal documents (laws, decrees, consolidated texts) number chapters with Roman
# numerals and articles as "Điều 113. <title>", all in body-size type, so neither the
# multi-level number rule nor the large-font rule sees them. Case-sensitive on purpose:
# "phần di sản" or a line that starts with a cross-reference ("Điều 36 của Bộ luật này")
# must not become a heading.
_LEGAL_HEADING_RE = re.compile(
    r'^(?:(?:Chương|CHƯƠNG|Phần|PHẦN)\s+[IVXLCDM]+\b'
    r'|Mục\s+\d+\s*$'
    r'|Điều\s+\d+[a-zđ]?\.\s+\S)'
)


def is_heading_pattern(text: str) -> bool:
    text_stripped = text.strip()
    text_lower = text_stripped.lower()
    if re.match(r'^(chương|phần|chapter|part)\s+\d+', text_lower):
        return True
    if _LEGAL_HEADING_RE.match(text_stripped):
        return True
    return False


# What the image pipelines store when the vision call fails: the PDF path returns
# "[Lỗi khi tạo summary: ...]", the DOCX path a fixed English sentence. Indexing these
# puts an error message into retrieval as if it were document content.
_FAILED_IMAGE_SUMMARIES = ("[Lỗi khi tạo summary", "Image content (summary unavailable)", "[Không có summary]")


def is_failed_image_summary(summary: Optional[str]) -> bool:
    text = (summary or "").strip()
    return not text or text.startswith(_FAILED_IMAGE_SUMMARIES)

def is_valid_heading(text: str) -> bool:
    has_multilevel_number = extract_heading_number(text) is not None
    has_chuong_pattern = is_heading_pattern(text)
    return has_multilevel_number or has_chuong_pattern

def extract_heading_number(text: str) -> Optional[str]:
    text_stripped = text.strip()
    match = re.match(r'^(\d+(?:\.\d+){1,3})\.\s+([A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴĐA-z])', text_stripped)
    if match:
        heading_num = match.group(1)
        if '.' in heading_num:
            remaining_text = text_stripped[match.end(1) + 1:].strip()
            if len(remaining_text) >= 10:
                return heading_num
    return None

def get_heading_level(heading_num: str) -> int:
    return heading_num.count('.') + 1 if heading_num else 0

def is_parent_of(parent_num: str, child_num: str) -> bool:
    if not parent_num or not child_num:
        return False
    parent_parts = parent_num.split('.')
    child_parts = child_num.split('.')
    if len(child_parts) != len(parent_parts) + 1:
        return False
    return child_parts[:len(parent_parts)] == parent_parts

def merge_short_sections(sections: List[Dict[str, Any]], min_length: int = 400) -> List[Dict[str, Any]]:
    if not sections:
        return []
    sections = [s for s in sections if len(s['content'].strip()) > 0]
    if not sections:
        return []
    for section in sections:
        heading_num = extract_heading_number(section['heading'])
        section['heading_number'] = heading_num
        section['level'] = get_heading_level(heading_num) if heading_num else 0
    max_iterations = 10
    iteration = 0
    while iteration < max_iterations:
        iteration += 1
        merged = []
        i = 0
        has_merged = False
        while i < len(sections):
            current = sections[i]
            full_content = current['heading']
            if current['content'].strip():
                full_content = f"{current['heading']}\n\n{current['content']}"
            content_length = len(full_content.strip())
            current_num = current.get('heading_number')
            if is_table_of_contents_section(current['heading'], current['content']):
                i += 1
                continue
            if content_length < min_length and i < len(sections) - 1:
                next_section = sections[i + 1]
                next_num = next_section.get('heading_number')
                if is_table_of_contents_section(next_section['heading'], next_section['content']):
                    merged.append(current)
                    i += 1
                    continue
                if current_num and next_num and is_parent_of(current_num, next_num):
                    merged_content_parts = []
                    if current['content'].strip():
                        merged_content_parts.append(current['content'].strip())
                    merged_content_parts.append(next_section['heading'])
                    if next_section['content'].strip():
                        merged_content_parts.append(next_section['content'].strip())
                    merged_content = '\n\n'.join(merged_content_parts)
                    merged_section = {
                        'type': 'text',
                        'heading': current['heading'],
                        'heading_number': current_num,
                        'level': current['level'],
                        'content': merged_content
                    }
                    # Thêm page info nếu có (cho PDF)
                    if 'page_start' in current:
                        merged_section['page_start'] = current['page_start']
                        merged_section['page_end'] = next_section['page_end']
                    
                    merged.append(merged_section)
                    has_merged = True
                    i += 2
                else:
                    merged_content_parts = []
                    merged_content_parts.append(current['heading'])
                    if current['content'].strip():
                        merged_content_parts.append(current['content'].strip())
                    merged_content_parts.append(next_section['heading'])
                    if next_section['content'].strip():
                        merged_content_parts.append(next_section['content'].strip())
                    merged_content = '\n\n'.join(merged_content_parts)
                    merged_section = {
                        'type': 'text',
                        'heading': current['heading'],
                        'heading_number': current_num or next_num,
                        'level': current['level'] if current_num else next_section['level'],
                        'content': merged_content
                    }
                    # Thêm page info nếu có (cho PDF)
                    if 'page_start' in current:
                        merged_section['page_start'] = current['page_start']
                        merged_section['page_end'] = next_section['page_end']
                    merged.append(merged_section)
                    has_merged = True
                    i += 2
            else:
                merged.append(current)
                i += 1
        sections = merged
        if not has_merged:
            break
    if sections:
        final_short = []
        for s in sections:
            full = s['heading']
            if s['content'].strip():
                full = f"{s['heading']}\n\n{s['content']}"
            if len(full) < min_length:
                final_short.append((s['heading'], len(full)))
    for section in sections:
        if 'heading_number' in section:
            del section['heading_number']
        if 'level' in section:
            del section['level']
    return sections

from typing import Dict, Any, List
import re

def _split_chunk_by_paragraphs(chunk: Dict[str, Any], max_chunk_size: int, min_sub_chunk_size: int) -> List[Dict[str, Any]]:
    """
    Hàm phụ trợ: Chia một chunk thành các chunk nhỏ hơn dựa trên các đoạn văn.
    Sẽ gom nhóm các đoạn để đáp ứng min_sub_chunk_size.
    """
    content = chunk['content']
    paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]

    if not paragraphs:
        return [chunk]

    sub_chunk_contents = []
    current_batch = []
    current_length = 0

    for para in paragraphs:
        para_len = len(para)
        if current_batch and current_length + para_len + 2 > max_chunk_size:
            sub_chunk_contents.append('\n\n'.join(current_batch))
            current_batch = []
            current_length = 0
        
        current_batch.append(para)
        current_length += para_len

    if current_batch:
        sub_chunk_contents.append('\n\n'.join(current_batch))

    final_contents = []
    merging_buffer = ""
    for text in sub_chunk_contents:
        if not merging_buffer:
            merging_buffer = text
        else:
            merging_buffer += '\n\n' + text
        
        if len(merging_buffer) >= min_sub_chunk_size:
            final_contents.append(merging_buffer)
            merging_buffer = ""
    if merging_buffer:
        if final_contents:
            final_contents[-1] += '\n\n' + merging_buffer
        else:
            final_contents.append(merging_buffer)

    if len(final_contents) <= 1:
        return [chunk]

    sub_chunks = []
    for i, text_content in enumerate(final_contents):
        sub_chunk = {
            'chunk_id': None, 'type': chunk['type'], 'title': chunk['title'], 'content': text_content,
            'metadata': {
                **chunk['metadata'],
                'length': len(text_content), 'sub_chunk': True,
                'parent_chunk_id': chunk.get('chunk_id'), 'split_method': 'paragraph',
                'paragraph_chunk_index': i + 1
            }
        }
        sub_chunks.append(sub_chunk)
        
    return sub_chunks

def split_long_chunk_by_numbered_items(chunk: Dict[str, Any], max_chunk_size: int = 2000, min_sub_chunk_size: int = 500) -> List[Dict[str, Any]]:
    content = chunk['content']
    if len(content) < max_chunk_size:
        return [chunk]
    pattern = r'^\d{1,2}\.\s+[A-ZÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]'
    lines = content.split('\n')
    numbered_items = []
    for i, line in enumerate(lines):
        if re.match(pattern, line.strip()):
            numbered_items.append((i, line.strip()))
    if len(numbered_items) < 2:
        return [chunk]
    items_content = []
    for idx, (line_idx, item_line) in enumerate(numbered_items):
        start_idx = line_idx
        if idx + 1 < len(numbered_items):
            end_idx = numbered_items[idx + 1][0]
        else:
            end_idx = len(lines)
        item_content_lines = lines[start_idx:end_idx]
        item_content = '\n'.join(item_content_lines).strip()
        if len(item_content) >= 50:
            items_content.append((idx + 1, item_content))
    current_batch = []
    current_batch_length = 0
    sub_chunks = []
    title = chunk['title']
    for item_num, item_content in items_content:
        full_item_content = f"{title}\n\n{item_content}"
        item_length = len(full_item_content)
        if current_batch and (current_batch_length + item_length > max_chunk_size or current_batch_length >= min_sub_chunk_size):
            batch_content = '\n\n'.join([content for _, content in current_batch])
            sub_chunk_content = f"{title}\n\n{batch_content}"
            sub_chunk = {
                'chunk_id': None,
                'type': chunk['type'],
                'title': title,
                'content': sub_chunk_content,
                'metadata': {
                    **chunk['metadata'],
                    'length': len(sub_chunk_content),
                    'sub_chunk': True,
                    'parent_chunk_id': chunk.get('chunk_id'),
                    'items': [num for num, _ in current_batch]
                }
            }
            sub_chunks.append(sub_chunk)
            current_batch = []
            current_batch_length = 0
        current_batch.append((item_num, item_content))
        current_batch_length += item_length
    if current_batch:
        batch_content = '\n\n'.join([content for _, content in current_batch])
        sub_chunk_content = f"{title}\n\n{batch_content}"
        if len(sub_chunk_content) < min_sub_chunk_size and sub_chunks:
            last_chunk = sub_chunks[-1]
            last_chunk['content'] += f"\n\n{batch_content}"
            last_chunk['metadata']['length'] = len(last_chunk['content'])
            last_chunk['metadata']['items'].extend([num for num, _ in current_batch])
        else:
            sub_chunk = {
                'chunk_id': None,
                'type': chunk['type'],
                'title': title,
                'content': sub_chunk_content,
                'metadata': {
                    **chunk['metadata'],
                    'length': len(sub_chunk_content),
                    'sub_chunk': True,
                    'parent_chunk_id': chunk.get('chunk_id'),
                    'items': [num for num, _ in current_batch]
                }
            }
            sub_chunks.append(sub_chunk)
    
    successful_split_by_items = sub_chunks and len(sub_chunks) > 1

    if successful_split_by_items:
        return sub_chunks
    else:
        if len(content) > max_chunk_size:
            return _split_chunk_by_paragraphs(chunk, max_chunk_size, min_sub_chunk_size)
        else:
            return [chunk]
    
