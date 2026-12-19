import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

try:
    import camelot
except ImportError:
    camelot = None

# camelot-py is commented out in requirements.txt. Without it no table is ever extracted, so the
# text pipeline must not drop the text inside table regions either (it would be lost entirely).
TABLE_EXTRACTION_AVAILABLE = camelot is not None

import fitz  
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def clean_and_process_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Xử lý và làm sạch DataFrame."""
    df = df.copy()

    def _normalize_text(x: Any) -> str:
        s = str(x) if x is not None else ''
        s = s.replace('\n', ' ').strip()
        return ' '.join(s.split())

    df = df.fillna('')
    df = df.map(_normalize_text)

    if all(str(col).isdigit() for col in df.columns):
        if len(df) > 0:
            first_row = df.iloc[0].tolist()
            if any(str(val).strip() and not str(val).strip().isdigit() for val in first_row):
                new_header = first_row
                df = df[1:].reset_index(drop=True)
                df.columns = new_header
    
    df = df.dropna(how='all').reset_index(drop=True)

    def _make_unique(cols):
        seen = {}
        new_cols = []
        for c in [str(c).strip() for c in cols]:
            if c not in seen:
                seen[c] = 0
                new_cols.append(c)
            else:
                seen[c] += 1
                new_cols.append(f"{c}_{seen[c]}")
        return new_cols

    df.columns = _make_unique(df.columns)

    if not df.empty:
        def _norm(s: Any) -> str:
            return _normalize_text(s).lower()

        def is_header_row(row):
            non_empty_cols = [c for c in df.columns if _norm(c)]
            if len(non_empty_cols) == 0:
                return False
            
            matches = sum(1 for c in non_empty_cols if _norm(row[c]) == _norm(c))
            
            if matches >= 3:
                return True
            if matches >= 2 and matches >= len(non_empty_cols) * 0.5:
                return True
            return False
        
        header_row_mask = df.apply(is_header_row, axis=1)
        if header_row_mask.any():
            df = df.loc[~header_row_mask].reset_index(drop=True)

    if not df.empty and len(df.columns) == 1:
        col = df.columns[0]
        first_val = _normalize_text(df.iloc[0, 0]).lower()
        if first_val == _normalize_text(col).lower():
            df = df.iloc[1:].reset_index(drop=True)
    return df

def is_table_valid(df: pd.DataFrame) -> bool:
    """Kiểm tra xem bảng có hợp lệ không (ít nhất 2 cột có nội dung)."""
    if df.empty or len(df) == 0:
        return False
    
    def _norm(s: Any) -> str:
        s = str(s).replace('\n', ' ')
        return ' '.join(s.split()).strip().lower()

    columns_with_content = 0
    
    for col in df.columns:
        ncol = _norm(col)
        non_empty_count = 0
        for val in df[col]:
            val_str = str(val).strip()
            nval = _norm(val)
            
            if val_str and not (val_str.isdigit() and len(val_str) <= 2) and nval != ncol:
                non_empty_count += 1
        
        if non_empty_count >= 1:
            columns_with_content += 1
    
    return columns_with_content >= 2


def _norm_text_for_skip(s: Any) -> str:
    s = str(s).replace('\n', ' ')
    return ' '.join(s.split()).strip().lower()


def should_skip_spurious_table(df: pd.DataFrame, title: Optional[str]) -> bool:
    """Bỏ qua các bảng nhiễu (caption bị nhận nhầm thành bảng)."""
    if df is None or df.empty:
        return True

    if len(df.columns) == 1:
        col = df.columns[0]
        ncol = _norm_text_for_skip(col)
        ntitle = _norm_text_for_skip(title) if title else None
        values = [_norm_text_for_skip(v) for v in df[col].tolist() if _norm_text_for_skip(v)]
        if not values:
            return True

        uvals = set(values)

        if len(uvals) == 1:
            only = next(iter(uvals))
            if only == ncol or (ntitle and only == ntitle):
                return True

        if len(values) <= 2:
            has_digit = any(any(ch.isdigit() for ch in v) for v in values)
            max_len = max((len(v) for v in values), default=0)
            if not has_digit and max_len <= 60:
                allowed = {ncol}
                if ntitle:
                    allowed.add(ntitle)
                if all(v in allowed for v in values):
                    return True

    return False


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Chuyển DataFrame sang Markdown."""
    if df is None or df.empty:
        return ""

    try:
        df_clean = df.loc[:, (df != '').any(axis=0)].copy()
    except Exception:
        non_empty_cols = []
        for c in df.columns:
            col_vals = df[c]
            has_any = False
            for v in col_vals:
                if str(v).strip() != '':
                    has_any = True
                    break
            if has_any:
                non_empty_cols.append(c)
        df_clean = df[non_empty_cols].copy() if non_empty_cols else pd.DataFrame()

    if df_clean.empty:
        return ""

    df_clean = df_clean.fillna('')
    df_clean = df_clean.map(lambda x: str(x).replace('\n', ' ').strip())
    
    def _make_unique(cols):
        seen = {}
        new_cols = []
        for c in [str(c).strip() for c in cols]:
            if c not in seen:
                seen[c] = 0
                new_cols.append(c)
            else:
                seen[c] += 1
                new_cols.append(f"{c}_{seen[c]}")
        return new_cols

    df_clean.columns = _make_unique(df_clean.columns)

    cols_to_drop = []
    total_rows = max(len(df_clean), 1)
    for col in df_clean.columns:
        s = df_clean[col].astype(str)
        bad_ratio = s.str.contains(r'dtype:|Name:', case=False, na=False).sum() / total_rows
        if bad_ratio > 0.5:
            cols_to_drop.append(col)

    if cols_to_drop:
        df_clean = df_clean.drop(columns=cols_to_drop)

    if df_clean.empty or len(df_clean.columns) == 0:
        return ""

    header = "| " + " | ".join(df_clean.columns.astype(str)) + " |"
    separator = "| " + " | ".join(["---"] * len(df_clean.columns)) + " |"

    body_lines = df_clean.to_csv(sep='|', header=False, index=False).strip().split('\n')
    formatted_body = "\n".join([f"| {line} |" for line in body_lines if line.strip().replace('|', '')])

    return "\n".join([header, separator, formatted_body])


def are_tables_continuation(df1: pd.DataFrame, df2: pd.DataFrame) -> bool:
    """Kiểm tra xem bảng 2 có phải là phần tiếp theo của bảng 1 không."""
    if len(df1.columns) != len(df2.columns):
        return False
    
    cols1 = [str(c).strip().lower() for c in df1.columns]
    cols2 = [str(c).strip().lower() for c in df2.columns]
    
    return cols1 == cols2


def merge_continued_tables(df1: pd.DataFrame, df2: pd.DataFrame) -> pd.DataFrame:
    """Ghép bảng bị ngắt."""
    if len(df1.columns) != len(df2.columns):
        return df1
    
    df2_copy = df2.copy()
    df2_copy.columns = df1.columns
    
    if len(df2_copy) > 0:
        first_row = df2_copy.iloc[0].tolist()
        if first_row == list(df1.columns):
            df2_copy = df2_copy.iloc[1:].reset_index(drop=True)
    
    if len(df2_copy) > 0 and len(df1) > 0:
        first_col_name = df2_copy.columns[0]
        first_cell_value = str(df2_copy.iloc[0][first_col_name]).strip()
        
        if not first_cell_value:
            logger.info("    → Phát hiện hàng bị ngắt ngang, đang nối nội dung...")
            df1_copy = df1.copy()
            last_row_idx = len(df1_copy) - 1
            
            for col in df1_copy.columns:
                df1_value = str(df1_copy.iloc[last_row_idx][col]).strip()
                df2_value = str(df2_copy.iloc[0][col]).strip()
                
                if df2_value:
                    if df1_value:
                        df1_copy.at[last_row_idx, col] = df1_value + ' ' + df2_value
                    else:
                        df1_copy.at[last_row_idx, col] = df2_value
            
            if len(df2_copy) > 1:
                remaining_rows = df2_copy.iloc[1:].reset_index(drop=True)
                df1_copy = pd.concat([df1_copy, remaining_rows], ignore_index=True)
            
            return df1_copy
    
    merged = pd.concat([df1, df2_copy], ignore_index=True)
    return merged


def detect_header_footer_regions(text_blocks: List[tuple], page_height: float) -> tuple:
    """Phát hiện vùng header và footer của trang."""
    default_header_zone = page_height * 0.1
    default_footer_zone = page_height * 0.9
    
    header_bottom = 0
    footer_top = page_height
    
    for block in text_blocks:
        block_y0, block_y1 = block[1], block[3]
        block_text = block[4].strip().lower()
        
        if block_y1 < default_header_zone:
            header_bottom = max(header_bottom, block_y1)
        
        if block_y0 > default_footer_zone:
            footer_top = min(footer_top, block_y0)
    
    header_bottom += 5
    footer_top -= 5
    
    return header_bottom, footer_top


def is_table_at_page_top(table_bbox: List[float], header_bottom: float, threshold: float = 100) -> bool:
    """Kiểm tra xem bảng có nằm ở đầu trang không."""
    if not table_bbox:
        return False
    
    table_y0 = table_bbox[1]
    distance_from_header = table_y0 - header_bottom
    
    return distance_from_header <= threshold


def find_table_title(text_blocks: List[tuple], table_bbox: List[float], page_height: float) -> Optional[str]:
    """Tìm tiêu đề của bảng (text block gần nhất phía trên)."""
    if not table_bbox:
        return None
        
    table_x0, table_y0, table_x1, table_y1 = table_bbox
    candidates = []
    
    for block in text_blocks:
        block_x0, block_y0, block_x1, block_y1 = block[:4]
        block_text = block[4].strip()
        
        if not block_text:
            continue
            
        if block_y1 <= table_y0:
            horizontal_overlap = not (block_x1 < table_x0 or block_x0 > table_x1)
            
            if horizontal_overlap:
                distance = table_y0 - block_y1
                candidates.append({
                    'text': block_text,
                    'distance': distance,
                    'y1': block_y1
                })
    
    candidates.sort(key=lambda x: x['distance'])
    
    if candidates and candidates[0]['distance'] < 100:
        return candidates[0]['text']
    
    return None


def extract_tables_from_pdf(pdf_path: str, doc: Optional[fitz.Document] = None) -> List[Dict[str, Any]]:
    """Trích xuất các bảng từ PDF kèm tiêu đề và tự động ghép bảng bị ngắt."""
    logger.info(f"Bắt đầu trích xuất bảng từ file: {pdf_path}")
    
    tables_data = []
    if not TABLE_EXTRACTION_AVAILABLE:
        # Same result as before (no tables), without running page.find_tables() on every page
        # (~1.4 s/page) and logging one error per page.
        logger.warning("camelot-py chưa cài: bỏ qua trích xuất bảng, chữ trong bảng giữ lại như text thường.")
        return tables_data
    
    # Sử dụng doc truyền vào hoặc mở mới nếu không có
    should_close = False
    if doc is None:
        doc = fitz.open(pdf_path)
        should_close = True
        
    previous_table_info = None
    
    for page_num, page in enumerate(doc):
        page_index = page_num + 1
        logger.info(f"Đang xử lý trang {page_index}/{len(doc)}...")
        
        text_blocks = page.get_text("blocks")
        page_height = page.rect.height
        
        header_bottom, footer_top = detect_header_footer_regions(text_blocks, page_height)
        logger.info(f"  → Vùng header: 0 - {header_bottom:.1f}, footer: {footer_top:.1f} - {page_height:.1f}")
        
        # Trích xuất bảng bằng Camelot
        try:
            tables_on_page = camelot.read_pdf(
                pdf_path,
                pages=str(page_index),
                flavor='lattice',
                line_scale=40,
                copy_text=['v']
            )
            logger.info(f"Trang {page_index}: Tìm thấy {tables_on_page.n} bảng")
        except Exception as e:
            logger.warning(f"Trang {page_index}: Lỗi khi trích xuất bảng. Lỗi: {e}")
            tables_on_page = []
        
        table_areas = [tb.bbox for tb in page.find_tables()]
        
        for i, table in enumerate(tables_on_page):
            bbox = table_areas[i] if i < len(table_areas) else None
            df = clean_and_process_dataframe(table.df.copy())
            
            if not is_table_valid(df):
                logger.info(f"  ⊗ Bỏ qua bảng {i + 1} (không có nội dung hoặc quá ít dữ liệu)")
                continue
            
            is_continuation = False
            if previous_table_info and i == 0:
                if are_tables_continuation(previous_table_info['dataframe'], df):
                    is_at_top = is_table_at_page_top(bbox, header_bottom) if bbox else False
                    
                    if is_at_top:
                        logger.info(f"  ⚡ Phát hiện bảng bị ngắt! Ghép với bảng từ trang {previous_table_info['pages']}")
                        
                        merged_df = merge_continued_tables(previous_table_info['dataframe'], df)
                        
                        tables_data[-1]['dataframe'] = merged_df
                        tables_data[-1]['markdown'] = dataframe_to_markdown(merged_df)
                        tables_data[-1]['pages'] = f"{previous_table_info['pages'].split('-')[0]}-{page_index}"
                        
                        previous_table_info['dataframe'] = merged_df
                        previous_table_info['pages'] = tables_data[-1]['pages']
                        
                        is_continuation = True
                    else:
                        logger.info(f"  ⊗ Bảng có cùng cấu trúc nhưng không nằm ở đầu trang → Không nối (bảng độc lập)")
                        previous_table_info = None
            
            if not is_continuation:
                title = find_table_title(text_blocks, bbox, page_height)
                if not title:
                    title = f"Bảng trang {page_index}"

                if should_skip_spurious_table(df, title):
                    logger.info(f"  ⊗ Bỏ qua bảng {i + 1} (nghi caption/1 cột trùng tiêu đề: '{title}')")
                    continue

                markdown_table = dataframe_to_markdown(df)

                table_info = {
                    'page': page_index,
                    'pages': str(page_index),
                    'table_number': len(tables_data) + 1,
                    'title': title,
                    'markdown': markdown_table,
                    'bbox': bbox,
                    'dataframe': df
                }

                tables_data.append(table_info)
                logger.info(f"  ✓ Bảng {len(tables_data)}: '{title}'")
                
                if i == len(tables_on_page) - 1:
                    previous_table_info = table_info
    
    if should_close:
        doc.close()
    
    for table in tables_data:
        if 'dataframe' in table:
            del table['dataframe']
    
    logger.info(f"Hoàn tất! Tổng cộng trích xuất được {len(tables_data)} bảng")
    
    return tables_data


def save_tables_to_txt(tables_data: List[Dict[str, Any]], output_path: str):
    """Lưu các bảng đã trích xuất vào file txt dưới dạng Markdown."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("# CÁC BẢNG TRÍCH XUẤT TỪ PDF\n\n")
        f.write("=" * 80 + "\n\n")
        
        for idx, table in enumerate(tables_data, 1):
            f.write(f"## {table['title']}\n\n")
            
            page_info = table.get('pages', str(table['page']))
            f.write(f"**Trang:** {page_info} | **Bảng số:** {table['table_number']}\n\n")
            
            f.write(table['markdown'])
            f.write("\n\n")
            f.write("-" * 80 + "\n\n")
    
    logger.info(f"Đã lưu {len(tables_data)} bảng vào file: {output_path}")


def main():
    """Chạy script từ command line."""
    parser = argparse.ArgumentParser(
        description="Trích xuất các bảng và tên bảng từ file PDF"
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Đường dẫn đến file PDF input"
    )
    parser.add_argument(
        "--output",
        "-o",
        default="tables_output.txt",
        help="Đường dẫn đến file txt output (mặc định: tables_output.txt)"
    )
    
    args = parser.parse_args()
    
    if not Path(args.input).exists():
        logger.error(f"File không tồn tại: {args.input}")
        return
    
    tables_data = extract_tables_from_pdf(args.input)
    
    if tables_data:
        save_tables_to_txt(tables_data, args.output)
        print(f"\n✓ Hoàn tất! Đã trích xuất {len(tables_data)} bảng và lưu vào {args.output}")
    else:
        print("\n⚠️ Không tìm thấy bảng nào trong file PDF")


if __name__ == "__main__":
    main()
