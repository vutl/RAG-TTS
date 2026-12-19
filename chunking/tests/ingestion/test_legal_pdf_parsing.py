"""PDF text pipeline on documents whose headings are not "1.2. Title" or large type.

Found on a Vietnamese consolidated law (86 pages): only the signature page was indexed,
because (1) "Chương I" / "Điều 113. ..." were not headings, (2) all text before the first
heading was dropped, (3) headings in the top/bottom 10% of a page were cut as header/footer,
and (4) the failed image summary was indexed as content.
"""
import fitz

from app.ingestion.pdf.legacy_pipeline import extract_headings_and_text
from app.utils.header_detector import detect_header_footer_regions
from app.utils.text_processing import is_failed_image_summary, is_heading_pattern


def test_legal_headings():
    assert is_heading_pattern("Chương I")
    assert is_heading_pattern("CHƯƠNG XVII")
    assert is_heading_pattern("Mục 2")
    assert is_heading_pattern("Điều 113. Nghỉ hằng năm")
    assert is_heading_pattern("Điều 4a. Điều khoản bổ sung")
    assert is_heading_pattern("Chương 3 Quy định chung")  # original rule still holds


def test_legal_heading_rejects_body_text():
    assert not is_heading_pattern("Điều 36 của Bộ luật này quy định")  # cross-reference
    assert not is_heading_pattern("điều 5. viết thường")
    assert not is_heading_pattern("phần di sản được chia")  # "di" is not a Roman numeral here
    assert not is_heading_pattern("Mục 1 Chương này áp dụng")


def test_failed_image_summary():
    assert is_failed_image_summary("[Lỗi khi tạo summary: Error code: 400 - model does not support multimodal]")
    assert is_failed_image_summary("Image content (summary unavailable)")
    assert is_failed_image_summary("")
    assert is_failed_image_summary(None)
    assert not is_failed_image_summary("Ảnh chụp màn hình đăng nhập với hai ô tài khoản và mật khẩu.")


def _block(y0, y1, text):
    return (85.0, y0, 540.0, y1, text, 0, 0)


def test_heading_at_page_edges_is_content_page_number_is_not():
    h = 842.0
    top = [_block(29, 43, "8 \n"), _block(50, 80, "Điều 18. Thẩm quyền giao kết \n"), _block(90, 400, "x" * 300)]
    header_bottom, _ = detect_header_footer_regions(top, h)
    assert 43 <= header_bottom < 50  # page number cut, heading kept

    bottom = [_block(100, 700, "x" * 300), _block(726, 759, "3. Người lao động nữ mang thai.\nĐiều 38. Hủy bỏ \n")]
    _, footer_top = detect_header_footer_regions(bottom, h)
    assert footer_top == h  # no footer found: nothing is cut


def test_text_before_first_heading_is_kept(tmp_path):
    pdf = tmp_path / "doc.pdf"
    doc = fitz.open()
    page = doc.new_page()
    lines = ["Preamble line that comes before any heading of the document.",
             "Chapter 1 General provisions",
             "Body of chapter one, long enough to be a section on its own."]
    for i, line in enumerate(lines):
        page.insert_text((72, 120 + 40 * i), line, fontsize=11)
    doc.save(pdf)
    doc.close()

    sections = extract_headings_and_text(str(pdf))
    text = "\n".join(s["heading"] + "\n" + s["content"] for s in sections)
    assert "Preamble line" in text
    assert any(s["heading"].startswith("Chapter 1") for s in sections)
