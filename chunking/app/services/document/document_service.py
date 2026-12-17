from __future__ import annotations

from datetime import datetime
import uuid

from app.domain import DocumentRecord, DocumentStatus
from app.repositories.interfaces import DocumentRepository


class DocumentService:
    def __init__(self, repository: DocumentRepository):
        self.repository = repository

    def register_document(
        self,
        *,
        workspace_id: str,
        original_filename: str,
        stored_path: str,
        file_type: str,
        document_id: str | None = None,
        metadata: dict | None = None,
    ) -> DocumentRecord:
        document = DocumentRecord(
            document_id=document_id or f"doc_{uuid.uuid4().hex[:12]}",
            workspace_id=workspace_id,
            original_filename=original_filename,
            stored_path=stored_path,
            file_type=file_type,
            status=DocumentStatus.UPLOADED,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
            metadata=metadata or {},
        )
        return self.repository.create(document)

    def get_document(self, document_id: str) -> DocumentRecord | None:
        return self.repository.get_by_id(document_id)

    def list_documents(self, workspace_id: str) -> list[DocumentRecord]:
        return self.repository.list_by_workspace(workspace_id)

    def list_indexed_documents(self, workspace_id: str) -> list[DocumentRecord]:
        return [
            document
            for document in self.list_documents(workspace_id)
            if document.status is DocumentStatus.INDEXED
        ]

    def save_document(self, document: DocumentRecord) -> DocumentRecord:
        return self.repository.update(document)

    def update_status(
        self,
        document_id: str,
        status: DocumentStatus,
        *,
        error_message: str | None = None,
    ) -> DocumentRecord | None:
        return self.repository.update_status(
            document_id,
            status,
            error_message=error_message,
        )

    def delete_document(self, document_id: str) -> bool:
        return self.repository.delete(document_id)
