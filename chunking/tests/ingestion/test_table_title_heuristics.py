import unittest

from app.ingestion.heuristics import find_table_title_from_previous_elements


class TableTitleHeuristicsTestCase(unittest.TestCase):
    def test_matches_explicit_vietnamese_title(self) -> None:
        elements = [
            ("paragraph", "Bảng 3: Doanh thu theo quý"),
            ("table", None),
        ]

        title = find_table_title_from_previous_elements(elements, 1)

        self.assertEqual(title, "Bảng 3: Doanh thu theo quý")

    def test_skips_metadata_lines_before_matching_title(self) -> None:
        elements = [
            ("paragraph", "Bảng 4 - Chi tiết tài sản"),
            ("paragraph", "Trang 1/10"),
            ("table", None),
        ]

        title = find_table_title_from_previous_elements(
            elements,
            2,
            metadata_predicate=lambda text: text.startswith("Trang "),
        )

        self.assertEqual(title, "Bảng 4 - Chi tiết tài sản")

    def test_stops_when_previous_paragraph_is_too_long(self) -> None:
        elements = [
            ("paragraph", "Bảng 5: Không nên thấy"),
            ("paragraph", "x" * 401),
            ("table", None),
        ]

        title = find_table_title_from_previous_elements(elements, 2)

        self.assertIsNone(title)

    def test_uses_heading_like_fallback_within_short_lookback(self) -> None:
        elements = [
            ("paragraph", "1. Tổng quan danh mục"),
            ("table", None),
        ]

        title = find_table_title_from_previous_elements(elements, 1)

        self.assertEqual(title, "1. Tổng quan danh mục")


if __name__ == "__main__":
    unittest.main()
