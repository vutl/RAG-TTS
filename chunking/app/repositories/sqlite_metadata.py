from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sqlite3
from typing import Optional

from app.domain import DocumentRecord, DocumentStatus, WorkspaceRecord
from app.repositories.interfaces import DocumentRepository, WorkspaceRepository


def _utc_now() -> str:
    return datetime.utcnow().isoformat()


def _loads(value: str | None) -> dict:
    if not value:
        return {}
    return json.loads(value)


def _dumps(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False)


class SQLiteMetadataStore:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)

    def initialize(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workspaces (
                    workspace_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    collection_name TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    original_filename TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    page_count INTEGER NOT NULL DEFAULT 0,
                    image_count INTEGER NOT NULL DEFAULT 0,
                    table_count INTEGER NOT NULL DEFAULT 0,
                    parser_version TEXT,
                    processing_time_ms INTEGER NOT NULL DEFAULT 0,
                    asset_dir TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY(workspace_id) REFERENCES workspaces(workspace_id) ON DELETE CASCADE
                )
                """
            )

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn


class SQLiteWorkspaceRepository(WorkspaceRepository):
    def __init__(self, store: SQLiteMetadataStore):
        self.store = store

    def initialize(self) -> None:
        self.store.initialize()

    def create(self, workspace: WorkspaceRecord) -> WorkspaceRecord:
        now = _utc_now()
        with self.store.connect() as conn:
            conn.execute(
                """
                INSERT INTO workspaces (
                    workspace_id, name, collection_name,
                    created_at, updated_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    workspace.workspace_id,
                    workspace.name,
                    workspace.collection_name,
                    now,
                    now,
                    _dumps(workspace.metadata),
                ),
            )
        return self.get_by_id(workspace.workspace_id) or workspace

    def get_by_id(self, workspace_id: str) -> Optional[WorkspaceRecord]:
        with self.store.connect() as conn:
            row = conn.execute(
                "SELECT * FROM workspaces WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchone()
        return _workspace_from_row(row) if row else None

    def get_by_collection_name(self, collection_name: str) -> Optional[WorkspaceRecord]:
        with self.store.connect() as conn:
            row = conn.execute(
                "SELECT * FROM workspaces WHERE collection_name = ?",
                (collection_name,),
            ).fetchone()
        return _workspace_from_row(row) if row else None

    def list_all(self) -> list[WorkspaceRecord]:
        with self.store.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM workspaces ORDER BY created_at DESC"
            ).fetchall()
        return [_workspace_from_row(row) for row in rows]

    def update(self, workspace: WorkspaceRecord) -> WorkspaceRecord:
        now = _utc_now()
        with self.store.connect() as conn:
            conn.execute(
                """
                UPDATE workspaces
                SET name = ?, collection_name = ?, updated_at = ?, metadata_json = ?
                WHERE workspace_id = ?
                """,
                (
                    workspace.name,
                    workspace.collection_name,
                    now,
                    _dumps(workspace.metadata),
                    workspace.workspace_id,
                ),
            )
        return self.get_by_id(workspace.workspace_id) or workspace

    def delete(self, workspace_id: str) -> bool:
        with self.store.connect() as conn:
            cur = conn.execute(
                "DELETE FROM workspaces WHERE workspace_id = ?",
                (workspace_id,),
            )
        return cur.rowcount > 0


class SQLiteDocumentRepository(DocumentRepository):
    def __init__(self, store: SQLiteMetadataStore):
        self.store = store

    def initialize(self) -> None:
        self.store.initialize()

    def create(self, document: DocumentRecord) -> DocumentRecord:
        now = _utc_now()
        with self.store.connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    document_id, workspace_id, original_filename, stored_path,
                    file_type, status, chunk_count, page_count, image_count,
                    table_count, parser_version, processing_time_ms, asset_dir,
                    error_message, created_at, updated_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document.document_id,
                    document.workspace_id,
                    document.original_filename,
                    document.stored_path,
                    document.file_type,
                    document.status.value,
                    document.chunk_count,
                    document.page_count,
                    document.image_count,
                    document.table_count,
                    document.parser_version,
                    document.processing_time_ms,
                    document.asset_dir,
                    document.error_message,
                    now,
                    now,
                    _dumps(document.metadata),
                ),
            )
        return self.get_by_id(document.document_id) or document

    def get_by_id(self, document_id: str) -> Optional[DocumentRecord]:
        with self.store.connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        return _document_from_row(row) if row else None

    def list_by_workspace(self, workspace_id: str) -> list[DocumentRecord]:
        with self.store.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM documents
                WHERE workspace_id = ?
                ORDER BY created_at DESC
                """,
                (workspace_id,),
            ).fetchall()
        return [_document_from_row(row) for row in rows]

    def update(self, document: DocumentRecord) -> DocumentRecord:
        now = _utc_now()
        with self.store.connect() as conn:
            conn.execute(
                """
                UPDATE documents
                SET original_filename = ?, stored_path = ?, file_type = ?, status = ?,
                    chunk_count = ?, page_count = ?, image_count = ?, table_count = ?,
                    parser_version = ?, processing_time_ms = ?, asset_dir = ?,
                    error_message = ?, updated_at = ?, metadata_json = ?
                WHERE document_id = ?
                """,
                (
                    document.original_filename,
                    document.stored_path,
                    document.file_type,
                    document.status.value,
                    document.chunk_count,
                    document.page_count,
                    document.image_count,
                    document.table_count,
                    document.parser_version,
                    document.processing_time_ms,
                    document.asset_dir,
                    document.error_message,
                    now,
                    _dumps(document.metadata),
                    document.document_id,
                ),
            )
        return self.get_by_id(document.document_id) or document

    def update_status(
        self,
        document_id: str,
        status: DocumentStatus,
        *,
        error_message: str | None = None,
    ) -> Optional[DocumentRecord]:
        now = _utc_now()
        with self.store.connect() as conn:
            conn.execute(
                """
                UPDATE documents
                SET status = ?, error_message = ?, updated_at = ?
                WHERE document_id = ?
                """,
                (status.value, error_message, now, document_id),
            )
        return self.get_by_id(document_id)

    def delete(self, document_id: str) -> bool:
        with self.store.connect() as conn:
            cur = conn.execute(
                "DELETE FROM documents WHERE document_id = ?",
                (document_id,),
            )
        return cur.rowcount > 0


def _workspace_from_row(row: sqlite3.Row) -> WorkspaceRecord:
    return WorkspaceRecord(
        workspace_id=row["workspace_id"],
        name=row["name"],
        collection_name=row["collection_name"],
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
        metadata=_loads(row["metadata_json"]),
    )


def _document_from_row(row: sqlite3.Row) -> DocumentRecord:
    return DocumentRecord(
        document_id=row["document_id"],
        workspace_id=row["workspace_id"],
        original_filename=row["original_filename"],
        stored_path=row["stored_path"],
        file_type=row["file_type"],
        status=DocumentStatus(row["status"]),
        chunk_count=row["chunk_count"],
        page_count=row["page_count"],
        image_count=row["image_count"],
        table_count=row["table_count"],
        parser_version=row["parser_version"],
        processing_time_ms=row["processing_time_ms"],
        asset_dir=row["asset_dir"],
        error_message=row["error_message"],
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
        metadata=_loads(row["metadata_json"]),
    )
