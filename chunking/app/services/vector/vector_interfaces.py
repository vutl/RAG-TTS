from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from app.domain import ChunkType, ParsedChunk, RetrievedChunk


class VectorService(ABC):
    @abstractmethod
    def ensure_workspace_collection(
        self,
        workspace_collection: str,
        *,
        vector_size: int = 1024,
    ) -> None:
        """Đảm bảo collection cho workspace tồn tại."""

    @abstractmethod
    async def async_ensure_workspace_collection(
        self,
        workspace_collection: str,
        *,
        vector_size: int = 1024,
    ) -> None:
        """Async version của ensure_workspace_collection."""

    @abstractmethod
    async def async_upsert_document_chunks(
        self,
        *,
        workspace_collection: str,
        document_name: str,
        chunks: Sequence[ParsedChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        """Index chunk của một document vào collection của workspace."""

    @abstractmethod
    async def async_query_workspace(
        self,
        *,
        workspace_collection: str,
        query_vector: Sequence[float],
        limit: int = 10,
        chunk_types: Sequence[str | ChunkType] | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Query workspace collection và trả về object model nội bộ."""

    @abstractmethod
    def delete_document(self, *, workspace_collection: str, document_id: str) -> bool:
        """Xóa toàn bộ vector thuộc một document trong workspace collection."""

    @abstractmethod
    def list_workspace_documents(self, workspace_collection: str) -> list[str]:
        """Liệt kê document_id hiện có trong workspace collection."""

    @abstractmethod
    def delete_workspace_collection(self, workspace_collection: str) -> bool:
        """Xóa toàn bộ collection của workspace."""

    @abstractmethod
    def upsert_document_chunks(
        self,
        *,
        workspace_collection: str,
        document_name: str,
        chunks: Sequence[ParsedChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        """Sync version của upsert_document_chunks."""

    @abstractmethod
    def query_workspace(
        self,
        *,
        workspace_collection: str,
        query_vector: Sequence[float],
        limit: int = 10,
        chunk_types: Sequence[str | ChunkType] | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Sync version của query_workspace."""

    @abstractmethod
    def list_workspace_chunks(
        self,
        workspace_collection: str,
        *,
        chunk_types: Sequence[str | ChunkType] | None = None,
        document_ids: Sequence[str] | None = None,
        limit: int = 10000,
    ) -> list[RetrievedChunk]:
        """Liệt kê chunk trong workspace collection."""

    @abstractmethod
    def migrate_legacy_document_collection(
        self,
        *,
        source_collection: str,
        workspace_collection: str,
        workspace_id: str,
        document_id: str,
        document_name: str,
    ) -> int:
        """Di chuyển dữ liệu từ legacy per-document collection sang workspace collection."""
