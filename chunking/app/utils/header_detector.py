import re
import logging
from typing import List, Dict, Tuple, Set
from collections import defaultdict

from app.utils.text_processing import is_heading_pattern


def _contains_heading(block_text: str) -> bool:
    # A block can hold the last line of one article plus the next heading.
    return any(is_heading_pattern(line) for line in block_text.splitlines())

logger = logging.getLogger(__name__)


def normalize_text(text: str) -> str:

    text = text.lower().strip()
    text = re.sub(r'\b\d+\b', '', text)
    text = re.sub(r'\b(page|trang|p\.)\s*', '', text, flags=re.IGNORECASE)
    text = ' '.join(text.split())
    return text


def is_page_number_block(text: str) -> bool:
    
    text = text.strip().lower()
    
    if re.match(r'^\d+$', text):
        return True
    
    if re.match(r'^(page|trang|p\.)\s*\d+$', text, re.IGNORECASE):
        return True
    
    if re.match(r'^\d+\s*/\s*\d+$', text):
        return True
    
    return False


def analyze_page_blocks(pages_data: List[Dict]) -> Tuple[Set[str], Set[str]]:
    
    if not pages_data:
        return set(), set()
    
    total_pages = len(pages_data)
    threshold = max(2, int(total_pages * 0.3))
    
    header_blocks = defaultdict(lambda: {'count': 0, 'positions': []})
    
    footer_blocks = defaultdict(lambda: {'count': 0, 'positions': []})
    
    for page_data in pages_data:
        page_height = page_data['height']
        header_zone = page_height * 0.12
        footer_zone = page_height * 0.92
        
        for block in page_data['blocks']:
            if len(block) < 5:
                continue
            
            x0, y0, x1, y1, text = block[:5]
            text = text.strip()
            
            if not text:
                continue
            
            normalized = normalize_text(text)
            
            if len(normalized) < 3:
                continue
            
            if y1 <= header_zone:
                header_blocks[normalized]['count'] += 1
                header_blocks[normalized]['positions'].append((y0, y1))
            
            if y0 >= footer_zone:
                footer_blocks[normalized]['count'] += 1
                footer_blocks[normalized]['positions'].append((y0, y1))
    
    header_patterns = set()
    for pattern, data in header_blocks.items():
        if data['count'] >= threshold:
            header_patterns.add(pattern)
            logger.debug(f"  Header pattern found: '{pattern}' ({data['count']}/{total_pages} pages)")
    
    footer_patterns = set()
    for pattern, data in footer_blocks.items():
        if data['count'] >= threshold:
            footer_patterns.add(pattern)
            logger.debug(f"  Footer pattern found: '{pattern}' ({data['count']}/{total_pages} pages)")
    
    return header_patterns, footer_patterns


def detect_header_footer_regions(
    text_blocks: List[tuple], 
    page_height: float,
    header_patterns: Set[str] = None,
    footer_patterns: Set[str] = None
) -> Tuple[float, float]:
    
    header_patterns = header_patterns or set()
    footer_patterns = footer_patterns or set()
    
    default_header_zone = page_height * 0.1
    default_footer_zone = page_height * 0.9
    
    # Without a header/footer candidate there is nothing to cut. Cutting the default 10% bands
    # anyway dropped real content, e.g. an article heading that starts low on a page.
    header_bottom = 0.0
    footer_top = page_height
    
    header_candidates = []
    footer_candidates = []
    
    for block in text_blocks:
        if len(block) < 5:
            continue
            
        block_y0, block_y1 = block[1], block[3]
        block_text = block[4].strip()
        
        if not block_text:
            continue
        
        block_normalized = normalize_text(block_text)
        
        if block_y1 < default_header_zone:
            is_header_candidate = False
            
            if is_page_number_block(block_text):
                is_header_candidate = True
            
            elif block_normalized in header_patterns:
                is_header_candidate = True
            
            # A short block at the top is usually a running header, but a section heading
            # ("Điều 18. Thẩm quyền ...", "Chương III") that happens to open a page is content.
            elif len(block_text) < 50 and not _contains_heading(block_text):
                is_header_candidate = True
            
            if is_header_candidate:
                header_candidates.append(block_y1)
        
        if block_y0 > default_footer_zone:
            is_footer_candidate = False
            
            if is_page_number_block(block_text):
                is_footer_candidate = True
            
            elif block_normalized in footer_patterns:
                is_footer_candidate = True
            
            elif len(block_text) < 100 and not _contains_heading(block_text):
                is_footer_candidate = True
            
            if is_footer_candidate:
                footer_candidates.append(block_y0)
    
    if header_candidates:
        header_bottom = max(header_candidates) + 5  # Thêm margin 10px
    
    if footer_candidates:
        footer_top = min(footer_candidates) - 5  # Trừ margin 10px
    
    return header_bottom, footer_top


def is_text_in_header_footer(
    text_bbox: Tuple[float, float, float, float], 
    header_bottom: float, 
    footer_top: float
) -> bool:
    
    x0, y0, x1, y1 = text_bbox
    
    if y1 <= header_bottom:
        return True
    
    if y0 >= footer_top:
        return True
    
    return False
