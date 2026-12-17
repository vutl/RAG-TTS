import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.providers import (
    get_document_processing_service,
    get_workspace_service,
    initialize_metadata_store,
    shutdown_model_services,
)


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest tài liệu qua full pipeline giống API upload")
    parser.add_argument("-i", "--input", required=True, help="Đường dẫn file .pdf, .docx hoặc .txt")
    parser.add_argument("--workspace-id", help="Workspace đã tồn tại để ingest vào")
    parser.add_argument("--workspace-name", help="Tên workspace cần tạo hoặc tái sử dụng")
    parser.add_argument(
        "--collection-name",
        help="Collection slug khi tạo workspace mới. Bỏ trống để tự sinh từ workspace name",
    )
    parser.add_argument(
        "--min-length",
        type=int,
        default=100,
        help="Giá trị min_length truyền vào processing pipeline (mặc định 100)",
    )
    return parser.parse_args()


def _resolve_workspace(input_path: Path, args: argparse.Namespace):
    workspace_service = get_workspace_service()

    if args.workspace_id:
        workspace = workspace_service.get_workspace(args.workspace_id)
        if workspace is None:
            raise ValueError(f"Không tìm thấy workspace '{args.workspace_id}'.")
        return workspace

    workspace_name = (args.workspace_name or input_path.stem).strip()
    if not workspace_name:
        raise ValueError("Không thể suy ra workspace name hợp lệ.")

    return workspace_service.ensure_workspace(
        workspace_name,
        collection_name=args.collection_name,
    )


async def main() -> int:
    args = _parse_args()
    input_path = Path(args.input).resolve()

    if not input_path.exists():
        logger.error("File không tồn tại: %s", input_path)
        return 1

    ext = input_path.suffix.lower()
    if ext not in {".pdf", ".docx", ".txt"}:
        logger.error("Chỉ hỗ trợ file .pdf, .docx hoặc .txt")
        return 1

    initialize_metadata_store()
    workspace = _resolve_workspace(input_path, args)
    processing_service = get_document_processing_service()

    logger.info(
        "Bắt đầu ingest file=%s workspace_id=%s collection=%s",
        input_path.name,
        workspace.workspace_id,
        workspace.collection_name,
    )

    try:
        result = await processing_service.process_file(
            workspace_id=workspace.workspace_id,
            source_path=str(input_path),
            original_filename=input_path.name,
            min_length=args.min_length,
        )
    finally:
        shutdown_model_services()

    document = result.document
    summary = {
        "workspace_id": workspace.workspace_id,
        "workspace_name": workspace.name,
        "collection_name": workspace.collection_name,
        "document_id": document.document_id,
        "original_filename": document.original_filename,
        "stored_path": document.stored_path,
        "asset_dir": document.asset_dir,
        "status": document.status.value,
        "indexed_chunk_count": result.indexed_chunk_count,
        "chunk_count": document.chunk_count,
        "page_count": document.page_count,
        "image_count": document.image_count,
        "table_count": document.table_count,
        "parser_version": document.parser_version,
        "duration_ms": result.duration_ms,
        "dedup": result.metadata.get("dedup", {}),
        "phase_timings_ms": result.metadata.get("phase_timings_ms", {}),
        "warnings": result.warnings,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
