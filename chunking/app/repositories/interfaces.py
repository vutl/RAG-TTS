from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from app.domain import DocumentRecord, DocumentStatus, WorkspaceRecord


class WorkspaceRepository(ABC):
    @abstractmethod
    def initialize(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def create(self, workspace: WorkspaceRecord) -> WorkspaceRecord:
        raise NotImplementedError

    @abstractmethod
    def get_by_id(self, workspace_id: str) -> Optional[WorkspaceRecord]:
        raise NotImplementedError

    @abstractmethod
    def get_by_collection_name(self, collection_name: str) -> Optional[WorkspaceRecord]:
        raise NotImplementedError

    @abstractmethod
    def list_all(self) -> list[WorkspaceRecord]:
        raise NotImplementedError

    @abstractmethod
    def update(self, workspace: WorkspaceRecord) -> WorkspaceRecord:
        raise NotImplementedError

    @abstractmethod
    def delete(self, workspace_id: str) -> bool:
        raise NotImplementedError


class DocumentRepository(ABC):
    @abstractmethod
    def initialize(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def create(self, document: DocumentRecord) -> DocumentRecord:
        raise NotImplementedError

    @abstractmethod
    def get_by_id(self, document_id: str) -> Optional[DocumentRecord]:
        raise NotImplementedError

    @abstractmethod
    def list_by_workspace(self, workspace_id: str) -> list[DocumentRecord]:
        raise NotImplementedError

    @abstractmethod
    def update(self, document: DocumentRecord) -> DocumentRecord:
        raise NotImplementedError

    @abstractmethod
    def update_status(
        self,
        document_id: str,
        status: DocumentStatus,
        *,
        error_message: str | None = None,
    ) -> Optional[DocumentRecord]:
        raise NotImplementedError

    @abstractmethod
    def delete(self, document_id: str) -> bool:
        raise NotImplementedError
