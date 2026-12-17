from __future__ import annotations

import logging

from app.domain import DocumentStatus
from app.services.document.document_service import DocumentService
from app.services.vector.vector_interfaces import VectorService
from app.services.workspace.workspace_service import WorkspaceService

logger = logging.getLogger(__name__)


class WorkspaceIndexMigrationService:
    def __init__(
        self,
        *,
        workspace_service: WorkspaceService,
        document_service: DocumentService,
        vector_service: VectorService,
    ) -> None:
        self.workspace_service = workspace_service
        self.document_service = document_service
        self.vector_service = vector_service

    def migrate_legacy_indexes(self) -> dict[str, int]:
        migrated_documents = 0
        migrated_points = 0

        for workspace in self.workspace_service.list_workspaces():
            target_collection = workspace.collection_name.strip()
            if not target_collection:
                continue

            for document in self.document_service.list_documents(workspace.workspace_id):
                if document.status is not DocumentStatus.INDEXED:
                    continue

                source_collection = str(document.metadata.get("collection_name", "")).strip()
                if not source_collection or source_collection == target_collection:
                    if source_collection != target_collection:
                        document.metadata["collection_name"] = target_collection
                        self.document_service.save_document(document)
                    continue

                moved_points = self.vector_service.migrate_legacy_document_collection(
                    source_collection=source_collection,
                    workspace_collection=target_collection,
                    workspace_id=workspace.workspace_id,
                    document_id=document.document_id,
                    document_name=document.original_filename,
                )

                document.metadata["collection_name"] = target_collection
                self.document_service.save_document(document)

                if moved_points > 0:
                    migrated_documents += 1
                    migrated_points += moved_points
                    logger.info(
                        "Migrated legacy collection '%s' -> '%s' for document '%s' (%s points).",
                        source_collection,
                        target_collection,
                        document.document_id,
                        moved_points,
                    )

        summary = {
            "migrated_documents": migrated_documents,
            "migrated_points": migrated_points,
        }
        if migrated_documents:
            logger.info("Workspace index migration completed: %s", summary)
        else:
            logger.info("Workspace index migration: no legacy collections found.")
        return summary
