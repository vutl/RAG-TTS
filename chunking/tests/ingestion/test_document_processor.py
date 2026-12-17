import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from app.ingestion.document_processor import UnifiedDocumentProcessor
from app.ingestion.inspector import DocumentInspector


class _FakePage:
    def get_text(self, _mode: str) -> str:
        return ""


class _FakePdfDoc:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> _FakePage:
        return _FakePage()


class DocumentProcessorTestCase(unittest.TestCase):
    def test_batch_process_discovers_only_supported_extensions_in_sorted_order(self) -> None:
        processor = UnifiedDocumentProcessor()
        processor.process_document = AsyncMock(return_value={"total_chunks": 1})

        with tempfile.TemporaryDirectory() as input_dir, tempfile.TemporaryDirectory() as output_dir:
            for filename in ["b.txt", "a.docx", "c.pdf", "ignored.pdf_scan", "note.md"]:
                Path(input_dir, filename).write_text("sample", encoding="utf-8")

            results = asyncio.run(processor.batch_process(input_dir, output_dir))

        self.assertEqual(len(results), 3)
        self.assertEqual(
            [Path(item["input_file"]).name for item in results],
            ["a.docx", "b.txt", "c.pdf"],
        )
        self.assertEqual(
            [Path(call.args[0]).name for call in processor.process_document.await_args_list],
            ["a.docx", "b.txt", "c.pdf"],
        )
        self.assertEqual(
            sorted(DocumentInspector.SUPPORTED_EXTENSIONS),
            [".docx", ".pdf", ".txt"],
        )

    def test_inspector_maps_scanned_pdf_to_pdf_scan_parser_key(self) -> None:
        inspector = DocumentInspector()

        with patch("app.ingestion.inspector.fitz.open", return_value=_FakePdfDoc()):
            profile = inspector.inspect("scan.pdf")

        self.assertTrue(profile.is_supported)
        self.assertTrue(profile.likely_scanned)
        self.assertEqual(profile.parser_key, ".pdf_scan")


if __name__ == "__main__":
    unittest.main()
