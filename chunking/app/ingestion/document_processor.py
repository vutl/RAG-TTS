import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Type

src_path = Path(__file__).parent.parent
sys.path.insert(0, str(src_path))

from app.domain import ParsedDocument
from app.ingestion.inspector import DocumentInspector, DocumentProfile
from app.ingestion.parsers.base import BaseParser
from app.ingestion.parsers.pdf_parser import PDFParser
from app.ingestion.parsers.pdf_scan_parser import PdfScanParser
from app.ingestion.parsers.docx_parser import DocxParser
from app.ingestion.parsers.txt_parser import TxtParser

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class UnifiedDocumentProcessor:
    """Xử lý tài liệu qua parser registry và document inspector."""
    
    PARSERS: Dict[str, Type[BaseParser]] = {
        '.pdf': PDFParser,
        '.pdf_scan': PdfScanParser,
        '.docx': DocxParser,
        '.txt': TxtParser,
    }
    
    def __init__(
        self,
        min_text_length: int = 100
    ):
        self.min_text_length = min_text_length
        self.inspector = DocumentInspector()

    def inspect_document(self, input_path: str) -> DocumentProfile:
        return self.inspector.inspect(input_path)

    def get_parser(self, profile: DocumentProfile) -> BaseParser:
        if not profile.is_supported:
            raise ValueError(
                f"Định dạng file không được hỗ trợ. "
                f"Chỉ hỗ trợ: {', '.join(sorted(DocumentInspector.SUPPORTED_EXTENSIONS))}"
            )

        parser_class = self.PARSERS.get(profile.parser_key)
        if parser_class is None:
            raise ValueError(
                f"Chưa có parser cho loại tài liệu '{profile.parser_key}'."
            )
        return parser_class()

    async def process_document_parsed(
        self,
        input_path: str,
        output_path: str,
        *,
        document_id: str | None = None,
        workspace_id: str = "legacy-workspace",
    ) -> ParsedDocument:
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Không tìm thấy file: {input_path}")

        profile = self.inspect_document(input_path)
        parser = self.get_parser(profile)
        effective_document_id = document_id or Path(input_path).stem

        logger.info("📄 Xử lý: %s - %s", profile.file_type, Path(input_path).name)
        logger.info("📁 Output: %s", output_path)
        if profile.warnings:
            for warning in profile.warnings:
                logger.warning("⚠️ %s", warning)

        parsed = await parser.parse_document(
            input_path=input_path,
            output_path=output_path,
            min_text_length=self.min_text_length,
            document_id=effective_document_id,
            workspace_id=workspace_id,
        )
        parsed.warnings.extend(profile.warnings)
        if profile.page_count and not parsed.page_count:
            parsed.page_count = profile.page_count
        return parsed
    
    async def process_document(self, input_path: str, output_path: str) -> dict:
        """
        Xử lý document và tạo chunks.
        
        Args:
            input_path: Đường dẫn file input (.pdf hoặc .docx)
            output_path: Đường dẫn file JSON output
            
        Returns:
            Dictionary chứa thông tin về chunks đã tạo
        """
        parsed = await self.process_document_parsed(input_path, output_path)
        return parsed.to_legacy_result()
    
    async def batch_process(self, input_dir: str, output_dir: str) -> list:
        """
        Xử lý tất cả các file trong thư mục.
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        results = []
        files_to_process = []
        
        for ext in sorted(DocumentInspector.SUPPORTED_EXTENSIONS):
            files_to_process.extend(input_path.glob(f'*{ext}'))
        files_to_process = sorted(files_to_process)
        
        if not files_to_process:
            logger.warning(f"Không tìm thấy file nào để xử lý trong {input_dir}")
            return results
        
        logger.info(f"🔍 Tìm thấy {len(files_to_process)} file để xử lý")
        
        for file_path in files_to_process:
            try:
                output_file = output_path / f"{file_path.stem}_chunks.json"
                logger.info(f"\n{'='*60}")
                result = await self.process_document(str(file_path), str(output_file))
                results.append({
                    'input_file': str(file_path),
                    'output_file': str(output_file),
                    'success': True,
                    'result': result
                })
            except Exception as e:
                logger.error(f"❌ Lỗi khi xử lý {file_path.name}: {e}")
                results.append({
                    'input_file': str(file_path),
                    'success': False,
                    'error': str(e)
                })
        
        return results


async def main():
    parser = argparse.ArgumentParser(
        description='Document Chunking Pipeline - Xử lý PDF & DOCX thành chunks',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Input/Output options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('-i', '--input', help='File input (.pdf hoặc .docx)')
    input_group.add_argument('--batch-input', help='Thư mục chứa các file để xử lý hàng loạt')
    
    parser.add_argument('-o', '--output', help='File JSON output (bắt buộc khi dùng -i)')
    parser.add_argument('--batch-output', help='Thư mục output cho xử lý hàng loạt')
    
    # Processing options
    parser.add_argument('--min-length', type=int, default=100,
                       help='Độ dài tối thiểu của text chunk (mặc định: 100)')
    
    args = parser.parse_args()
    
    if args.input and not args.output:
        parser.error("Tham số -o/--output là bắt buộc khi dùng -i/--input")
    
    if args.batch_input and not args.batch_output:
        parser.error("Tham số --batch-output là bắt buộc khi dùng --batch-input")
    
    processor = UnifiedDocumentProcessor(
        min_text_length=args.min_length
    )
    
    try:
        if args.input:
            # Single file processing
            result = await processor.process_document(args.input, args.output)
            logger.info("\n" + "="*60)
            logger.info(" Hoàn thành!")
            logger.info(f"Tổng số chunks: {result['total_chunks']}")
            logger.info(f"   - Bảng: {result['chunks_by_type']['table']}")
            logger.info(f"   - Ảnh: {result['chunks_by_type']['image']}")
            logger.info(f"   - Text: {result['chunks_by_type']['text']}")
            logger.info(f"Output: {args.output}")
        else:
            # Batch processing
            results = await processor.batch_process(args.batch_input, args.batch_output)
            
            logger.info("\n" + "="*60)
            logger.info("Hoàn thành xử lý hàng loạt!")
            
            success_count = sum(1 for r in results if r['success'])
            logger.info(f"📊 Kết quả: {success_count}/{len(results)} file thành công")
            
            if success_count < len(results):
                logger.info("\nCác file lỗi:")
                for r in results:
                    if not r['success']:
                        logger.info(f"   - {Path(r['input_file']).name}: {r['error']}")
    
    except Exception as e:
        logger.error(f" Lỗi: {e}")
        sys.exit(1)


if __name__ == '__main__':
    import asyncio
    asyncio.run(main())
