from __future__ import annotations

from datetime import datetime
import re
import uuid

from app.domain import WorkspaceRecord
from app.repositories.interfaces import WorkspaceRepository


class WorkspaceService:
    def __init__(self, repository: WorkspaceRepository):
        self.repository = repository

    def create_workspace(
        self,
        name: str,
        *,
        workspace_id: str | None = None,
        collection_name: str | None = None,
        metadata: dict | None = None,
    ) -> WorkspaceRecord:
        workspace = WorkspaceRecord(
            workspace_id=workspace_id or f"ws_{uuid.uuid4().hex[:8]}",
            name=name.strip(),
            collection_name=collection_name or _slugify(name),
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
            metadata=metadata or {},
        )
        return self.repository.create(workspace)

    def get_workspace(self, workspace_id: str) -> WorkspaceRecord | None:
        return self.repository.get_by_id(workspace_id)

    def get_workspace_by_collection(self, collection_name: str) -> WorkspaceRecord | None:
        return self.repository.get_by_collection_name(collection_name)

    def list_workspaces(self) -> list[WorkspaceRecord]:
        return self.repository.list_all()

    def ensure_workspace(self, name: str, *, collection_name: str | None = None) -> WorkspaceRecord:
        target_collection = collection_name or _slugify(name)
        existing = self.repository.get_by_collection_name(target_collection)
        if existing:
            return existing
        return self.create_workspace(name=name, collection_name=target_collection)

    def save_workspace(self, workspace: WorkspaceRecord) -> WorkspaceRecord:
        return self.repository.update(workspace)

    def delete_workspace(self, workspace_id: str) -> bool:
        return self.repository.delete(workspace_id)


def _slugify(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_") or f"ws_{uuid.uuid4().hex[:8]}"
