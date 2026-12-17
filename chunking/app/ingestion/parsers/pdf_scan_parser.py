from app.domain import ParsedDocument
from app.ingestion.parsers.base import BaseParser
from app.ingestion.pdf.docling_pipeline import create_chunks_from_pdf_with_docling


class PdfScanParser(BaseParser):
    parser_name = "pdf_scan_docling"

    async def parse_document(
        self,
        input_path: str,
        output_path: str,
        min_text_length: int = 100,
        *,
        document_id: str = "legacy-document",
        workspace_id: str = "legacy-workspace",
    ) -> ParsedDocument:
        result = create_chunks_from_pdf_with_docling(
            pdf_path=input_path,
            output_path=output_path,
            min_text_length=min_text_length,
        )
        return ParsedDocument.from_legacy_result(
            result,
            document_id=document_id,
            workspace_id=workspace_id,
            source_file=input_path,
            file_type="pdf",
        )
