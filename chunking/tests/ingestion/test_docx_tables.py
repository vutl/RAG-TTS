import unittest

from app.ingestion.docx_tables import chunk_table_rows_by_section, table_rows_to_markdown


class DocxTablesTestCase(unittest.TestCase):
    def test_table_rows_to_markdown_normalizes_newlines(self) -> None:
        rows = [
            ["Col A", "Col B"],
            ["Value 1", "Line 1\nLine 2"],
        ]

        markdown = table_rows_to_markdown(rows)

        self.assertEqual(
            markdown,
            "| Col A | Col B |\n| --- | --- |\n| Value 1 | Line 1 Line 2 |",
        )

    def test_chunk_table_rows_by_section_splits_and_preserves_metadata(self) -> None:
        rows = [
            ["ID", "Name", "Value"],
            ["1.1.1", "Section One", "A"],
            ["detail", "Section One Detail", "B"],
            ["1.1.2", "Section Two", "C"],
        ]

        chunks = chunk_table_rows_by_section(rows, "Bảng 1")

        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["title"], "Bảng 1")
        self.assertEqual(
            chunks[0]["metadata"],
            {"section_id": "1.1.1", "section_name": "Section One"},
        )
        self.assertIn("| 1.1.1 | Section One | A |", chunks[0]["content"])
        self.assertIn("| detail | Section One Detail | B |", chunks[0]["content"])
        self.assertEqual(
            chunks[1]["metadata"],
            {"section_id": "1.1.2", "section_name": "Section Two"},
        )

    def test_chunk_table_rows_by_section_returns_empty_without_section_markers(self) -> None:
        rows = [
            ["ID", "Name"],
            ["alpha", "First"],
            ["beta", "Second"],
        ]

        self.assertEqual(chunk_table_rows_by_section(rows, "Bảng 2"), [])


if __name__ == "__main__":
    unittest.main()
