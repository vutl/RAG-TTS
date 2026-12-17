import re
import logging
from typing import List, Dict, Any, Optional
from app.utils.header_detector import analyze_page_blocks, detect_header_footer_regions
from app.utils.text_processing import (
    is_heading_pattern,
    extract_heading_number,
    calculate_line_frequency
)

logger = logging.getLogger(__name__)

class PDFPageAnalyzer:
    def __init__(self, pages_data: List[Dict[str, Any]]):
        self.pages_data = pages_data
        self.header_patterns, self.footer_patterns = analyze_page_blocks(pages_data)

    def get_header_footer_bounds(self, page_blocks: List[Any], page_height: float):
        return detect_header_footer_regions(
            page_blocks,
            page_height,
            self.header_patterns,
            self.footer_patterns
        )

class HeadingDetector:
    def __init__(self, all_text_elements: List[Dict[str, Any]]):
        self.all_text_elements = all_text_elements
        self.avg_font_size = self._calculate_avg_font_size()
        self.heading_threshold = self.avg_font_size * 1.2
        
        # Calculate frequency for metadata filtering
        all_lines = [elem['text'] for elem in all_text_elements]
        self.line_frequency, self.total_lines = calculate_line_frequency(all_lines)
        
        logger.info(f"Font size trung bình: {self.avg_font_size:.2f}, ngưỡng heading: {self.heading_threshold:.2f}")

    def _calculate_avg_font_size(self) -> float:
        if not self.all_text_elements:
            return 0.0
        font_sizes = [elem['font_size'] for elem in self.all_text_elements]
        return sum(font_sizes) / len(font_sizes)

    def is_heading(self, text: str, font_size: float) -> bool:
        text = text.strip()
        heading_num = extract_heading_number(text)
        has_valid_heading_pattern = is_heading_pattern(text)
        
        is_large_font = font_size > self.heading_threshold
        is_not_just_number = not re.match(r'^[\d\.\s]+$', text)
        
        return (
            (heading_num is not None) or
            has_valid_heading_pattern or
            (is_large_font and is_not_just_number and len(text) < 200)
        )
