import logging
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import traceback
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.api.dependencies import (
    get_document_processing_service,
    get_document_service,
    get_workspace_service,
)
from app.api.schemas import DocumentResponse, DocumentSummaryResponse
from app.domain import DocumentRecord
from app.services.document.document_processing_service import DocumentProcessingService
from app.services.document.document_service import DocumentService
from app.services.workspace.workspace_service import WorkspaceService

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/documents/upload", tags=["Documents"])
async def upload_and_index_file(
    file: UploadFile = File(...),
    workspace_id: str | None = Form(default=None),
    workspace_name: str | None = Form(default=None),
    min_length: int = Form(default=100),
    workspace_service: WorkspaceService = Depends(get_workspace_service),
    processing_service: DocumentProcessingService = Depends(get_document_processing_service),
):
    try:
        ext = Path(file.filename or "").suffix.lower()
        if ext not in [".pdf", ".docx", ".txt"]:
            raise HTTPException(status_code=400, detail="Chỉ hỗ trợ .pdf, .docx hoặc .txt")

        workspace = _resolve_workspace(
            workspace_id=workspace_id,
            workspace_name=workspace_name,
            workspace_service=workspace_service,
        )

        with TemporaryDirectory(prefix="rag_upload_") as tmp_dir:
            temp_input = Path(tmp_dir) / f"{uuid.uuid4()}{ext}"
            with open(temp_input, "wb") as file_obj:
                shutil.copyfileobj(file.file, file_obj)

            result = await processing_service.process_file(
                workspace_id=workspace.workspace_id,
                source_path=str(temp_input),
                original_filename=file.filename or temp_input.name,
                min_length=min_length,
            )

        return {
            "message": "Xử lý và index thành công.",
            "workspace_id": workspace.workspace_id,
            "document": _document_response(result.document),
            "indexed_chunk_count": result.indexed_chunk_count,
            "duration_ms": result.duration_ms,
            "dedup": result.metadata.get("dedup", {}),
            "phase_timings_ms": result.metadata.get("phase_timings_ms", {}),
            "warnings": result.warnings,
        }
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Error in upload_and_index_file: %s", exc)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/documents", response_model=list[DocumentSummaryResponse], tags=["Documents"])
async def list_documents(
    workspace_id: str | None = None,
    workspace_service: WorkspaceService = Depends(get_workspace_service),
    document_service: DocumentService = Depends(get_document_service),
):
    if workspace_id:
        workspace = workspace_service.get_workspace(workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy workspace '{workspace_id}'.")
        documents = document_service.list_documents(workspace_id)
    else:
        documents = []
        for workspace in workspace_service.list_workspaces():
            documents.extend(document_service.list_documents(workspace.workspace_id))

    return [_document_summary_response(document) for document in documents]


@router.get("/documents/{document_id}", response_model=DocumentResponse, tags=["Documents"])
async def get_document_info(
    document_id: str,
    document_service: DocumentService = Depends(get_document_service),
):
    document = document_service.get_document(document_id)
    if document is None:
        raise HTTPException(
            status_code=404,
            detail=f"Không tìm thấy document '{document_id}'.",
        )
    return _document_response(document)


@router.delete("/documents/{document_id}", tags=["Documents"])
async def delete_document(
    document_id: str,
    processing_service: DocumentProcessingService = Depends(get_document_processing_service),
):
    deleted = processing_service.delete_document(document_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=f"Không tìm thấy document '{document_id}'.",
        )
    return {"message": f"Đã xóa document '{document_id}' thành công."}


def _resolve_workspace(
    *,
    workspace_id: str | None,
    workspace_name: str | None,
    workspace_service: WorkspaceService,
):
    if workspace_id:
        workspace = workspace_service.get_workspace(workspace_id)
        if workspace is None:
            raise ValueError(f"Không tìm thấy workspace '{workspace_id}'.")
        return workspace

    if workspace_name and workspace_name.strip():
        return workspace_service.ensure_workspace(workspace_name.strip())

    raise ValueError("Vui lòng cung cấp `workspace_id` hoặc `workspace_name` khi upload.")


def _document_response(document: DocumentRecord) -> DocumentResponse:
    return DocumentResponse(
        document_id=document.document_id,
        workspace_id=document.workspace_id,
        original_filename=document.original_filename,
        stored_path=document.stored_path,
        file_type=document.file_type,
        status=document.status.value,
        chunk_count=document.chunk_count,
        page_count=document.page_count,
        image_count=document.image_count,
        table_count=document.table_count,
        parser_version=document.parser_version,
        processing_time_ms=document.processing_time_ms,
        asset_dir=document.asset_dir,
        error_message=document.error_message,
        created_at=document.created_at,
        updated_at=document.updated_at,
        metadata=document.metadata,
    )


def _document_summary_response(document: DocumentRecord) -> DocumentSummaryResponse:
    text_count = max(document.chunk_count - document.image_count - document.table_count, 0)
    return DocumentSummaryResponse(
        document_id=document.document_id,
        workspace_id=document.workspace_id,
        name=document.original_filename,
        point_count=document.chunk_count,
        image_count=document.image_count,
        table_count=document.table_count,
        text_count=text_count,
    )
