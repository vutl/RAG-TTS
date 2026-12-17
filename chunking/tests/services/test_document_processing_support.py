import tempfile
import unittest
from pathlib import Path

from app.domain import ChunkType, ParsedChunk, ParsedImage, ParsedTable
from app.services.document.document_processing_support import (
    chunk_text,
    prepare_storage,
    serialize_image_asset,
    serialize_table_asset,
)


class DocumentProcessingSupportTestCase(unittest.TestCase):
    def test_prepare_storage_copies_source_into_workspace_processing_layout(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "sample.txt"
            source.write_text("hello", encoding="utf-8")

            paths = prepare_storage(
                upload_root=root / "uploads",
                processing_root=root / "processing",
                workspace_id="ws-1",
                document_id="doc-1",
                original_filename="report.txt",
                source_path=str(source),
            )

            self.assertTrue(paths.source_path.exists())
            self.assertEqual(paths.source_path.read_text(encoding="utf-8"), "hello")
            self.assertEqual(paths.source_path.name, "source.txt")
            self.assertEqual(paths.output_path.name, "parsed.json")

    def test_chunk_text_and_asset_serializers_preserve_fields(self) -> None:
        chunk = ParsedChunk(
            chunk_id="c1",
            document_id="d1",
            workspace_id="w1",
            chunk_type=ChunkType.TEXT,
            title="Title",
            content="Body",
            source_file="source.docx",
        )
        image = ParsedImage(
            image_id="img-1",
            file_path="images/img-1.png",
            page_no=2,
            title="Figure 1",
            caption="Caption",
            width=100,
            height=80,
            metadata={"kind": "chart"},
        )
        table = ParsedTable(
            table_id="tbl-1",
            content_markdown="| A |",
            page_no=3,
            caption="Table 1",
            metadata={"section": "2.1"},
        )

        self.assertEqual(chunk_text(chunk), "Title. Body")
        self.assertEqual(serialize_image_asset(image)["metadata"], {"kind": "chart"})
        self.assertEqual(serialize_table_asset(table)["metadata"], {"section": "2.1"})


if __name__ == "__main__":
    unittest.main()
