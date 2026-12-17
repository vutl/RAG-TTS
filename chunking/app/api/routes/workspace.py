from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import (
    get_document_processing_service,
    get_document_service,
    get_workspace_service,
)
from app.api.schemas import DocumentResponse, DocumentSummaryResponse, WorkspaceCreate, WorkspaceResponse
from app.domain import DocumentRecord, WorkspaceRecord
from app.services.document.document_processing_service import DocumentProcessingService
from app.services.document.document_service import DocumentService
from app.services.workspace.workspace_service import WorkspaceService

router = APIRouter()


@router.post("/workspaces", response_model=WorkspaceResponse, tags=["Workspaces"])
async def create_workspace(
    payload: WorkspaceCreate,
    workspace_service: WorkspaceService = Depends(get_workspace_service),
):
    workspace = workspace_service.create_workspace(
        payload.name,
        collection_name=payload.collection_name,
        metadata=payload.metadata,
    )
    return _workspace_response(workspace)


@router.get("/workspaces", response_model=list[WorkspaceResponse], tags=["Workspaces"])
async def list_workspaces(
    workspace_service: WorkspaceService = Depends(get_workspace_service),
):
    return [_workspace_response(workspace) for workspace in workspace_service.list_workspaces()]


@router.get("/workspaces/{workspace_id}", response_model=WorkspaceResponse, tags=["Workspaces"])
async def get_workspace(
    workspace_id: str,
    workspace_service: WorkspaceService = Depends(get_workspace_service),
):
    workspace = workspace_service.get_workspace(workspace_id)
    if workspace is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy workspace '{workspace_id}'.")
    return _workspace_response(workspace)


@router.delete("/workspaces/{workspace_id}", tags=["Workspaces"])
async def delete_workspace(
    workspace_id: str,
    workspace_service: WorkspaceService = Depends(get_workspace_service),
    document_service: DocumentService = Depends(get_document_service),
    processing_service: DocumentProcessingService = Depends(get_document_processing_service),
):
    workspace = workspace_service.get_workspace(workspace_id)
    if workspace is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy workspace '{workspace_id}'.")

    for document in document_service.list_documents(workspace_id):
        processing_service.delete_document(document.document_id)

    workspace_service.delete_workspace(workspace_id)
    return {"message": f"Đã xóa workspace '{workspace_id}' thành công."}


@router.get(
    "/workspaces/{workspace_id}/documents",
    response_model=list[DocumentSummaryResponse],
    tags=["Workspaces"],
)
async def list_workspace_documents(
    workspace_id: str,
    workspace_service: WorkspaceService = Depends(get_workspace_service),
    document_service: DocumentService = Depends(get_document_service),
):
    workspace = workspace_service.get_workspace(workspace_id)
    if workspace is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy workspace '{workspace_id}'.")
    return [
        _document_summary_response(document)
        for document in document_service.list_documents(workspace_id)
    ]


def _workspace_response(workspace: WorkspaceRecord) -> WorkspaceResponse:
    return WorkspaceResponse(
        workspace_id=workspace.workspace_id,
        name=workspace.name,
        collection_name=workspace.collection_name,
        created_at=workspace.created_at,
        updated_at=workspace.updated_at,
        metadata=workspace.metadata,
    )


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
