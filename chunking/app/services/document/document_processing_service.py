from __future__ import annotations

import logging
from pathlib import Path
from time import perf_counter
import uuid

from app.core.config import Settings
from app.domain import (
    DocumentStatus,
    ParsedChunk,
    ParsedDocument,
    ProcessingResult,
)
from app.ingestion.document_processor import UnifiedDocumentProcessor
from app.services.document.chunk_dedup_service import ChunkDedupService
from app.services.document.document_processing_support import (
    batched,
    chunk_text,
    persist_sanitized_parse_output,
    prepare_storage,
    run_phase,
    run_phase_async,
    serialize_image_asset,
    serialize_table_asset,
)
from app.services.document.document_service import DocumentService
from app.services.ml.embedding_service import EmbeddingService
from app.services.vector.vector_interfaces import VectorService
from app.services.workspace.workspace_service import WorkspaceService

logger = logging.getLogger(__name__)


class DocumentProcessingService:
    def __init__(
        self,
        *,
        settings: Settings,
        workspace_service: WorkspaceService,
        document_service: DocumentService,
        vector_service: VectorService,
        embedding_service: EmbeddingService,
        chunk_dedup_service: ChunkDedupService,
    ) -> None:
        self.settings = settings
        self.workspace_service = workspace_service
        self.document_service = document_service
        self.vector_service = vector_service
        self.embedding_service = embedding_service
        self.chunk_dedup_service = chunk_dedup_service

    async def process_file(
        self,
        *,
        workspace_id: str,
        source_path: str,
        original_filename: str,
        min_length: int = 100,
    ) -> ProcessingResult:
        workspace = self.workspace_service.get_workspace(workspace_id)
        if workspace is None:
            raise ValueError(f"Không tìm thấy workspace '{workspace_id}'.")

        document_id = f"doc_{uuid.uuid4().hex[:12]}"
        file_type = Path(original_filename).suffix.lower().lstrip(".")
        paths = prepare_storage(
            upload_root=self.settings.upload.root_dir,
            processing_root=self.settings.upload.processing_dir,
            workspace_id=workspace_id,
            document_id=document_id,
            original_filename=original_filename,
            source_path=source_path,
        )

        document = self.document_service.register_document(
            workspace_id=workspace_id,
            original_filename=original_filename,
            stored_path=str(paths.source_path),
            file_type=file_type,
            document_id=document_id,
            metadata={},
        )

        return await self.process_document(
            document_id=document.document_id,
            workspace_id=workspace_id,
            file_path=str(paths.source_path),
            original_filename=original_filename,
            output_path=paths.output_path,
            asset_dir=paths.asset_dir,
            min_length=min_length,
        )

    async def process_document(
        self,
        document_id: str,
        workspace_id: str,
        file_path: str,
        *,
        original_filename: str | None = None,
        output_path: Path | None = None,
        asset_dir: Path | None = None,
        min_length: int = 100,
    ) -> ProcessingResult:
        workspace = self.workspace_service.get_workspace(workspace_id)
        if workspace is None:
            raise ValueError(f"Không tìm thấy workspace '{workspace_id}'.")

        document = self.document_service.get_document(document_id)
        if document is None:
            raise ValueError(f"Không tìm thấy document '{document_id}'.")

        effective_filename = original_filename or document.original_filename or Path(file_path).name
        working_output_path = output_path or (Path(file_path).parent / "parsed.json")
        working_asset_dir = asset_dir or Path(document.asset_dir or Path(file_path).parent)
        working_asset_dir.mkdir(parents=True, exist_ok=True)

        overall_started = perf_counter()
        phase_timings_ms: dict[str, int] = {}
        parser_name = ""
        parsed_document: ParsedDocument | None = None
        dedup_stats: dict[str, int] = {}
        indexed_chunk_count = 0

        try:
            processor = UnifiedDocumentProcessor(min_text_length=min_length)

            profile, parser = run_phase(
                phase_timings_ms,
                "inspect",
                lambda: self._inspect_and_select_parser(processor, file_path),
            )
            parser_name = parser.parser_name

            self.document_service.update_status(document_id, DocumentStatus.PARSING)

            parsed_document = await run_phase_async(
                phase_timings_ms,
                "parse",
                lambda: processor.process_document_parsed(
                    input_path=file_path,
                    output_path=str(working_output_path),
                    document_id=document_id,
                    workspace_id=workspace_id,
                ),
            )

            deduped_chunks, dedup = run_phase(
                phase_timings_ms,
                "dedup",
                lambda: self.chunk_dedup_service.deduplicate(parsed_document.chunks),
            )
            parsed_document.chunks = deduped_chunks
            dedup_stats = dedup.to_dict()
            parsed_document.stats["dedup"] = dedup_stats

            run_phase(
                phase_timings_ms,
                "persist",
                lambda: persist_sanitized_parse_output(parsed_document, working_output_path),
            )

            self.document_service.update_status(document_id, DocumentStatus.INDEXING)

            collection_name = workspace.collection_name
            await run_phase_async(
                phase_timings_ms,
                "ensure_collection",
                lambda: self.vector_service.async_ensure_workspace_collection(
                    collection_name
                ),
            )
            indexed_chunk_count = await run_phase_async(
                phase_timings_ms,
                "index",
                lambda: self._index_parsed_document(
                    parsed_document=parsed_document,
                    collection_name=collection_name,
                    document_name=effective_filename,
                ),
            )

            duration_ms = int((perf_counter() - overall_started) * 1000)
            updated_document = self.document_service.get_document(document_id) or document
            updated_document.status = DocumentStatus.INDEXED
            updated_document.chunk_count = parsed_document.chunk_count
            updated_document.page_count = parsed_document.page_count
            updated_document.image_count = len(parsed_document.images)
            updated_document.table_count = len(parsed_document.tables)
            updated_document.parser_version = parser_name
            updated_document.asset_dir = str(working_asset_dir)
            updated_document.processing_time_ms = duration_ms
            updated_document.error_message = None
            updated_document.metadata = {
                **updated_document.metadata,
                "collection_name": collection_name,
                "workspace_name": workspace.name,
                "dedup": dedup_stats,
                "phase_timings_ms": dict(phase_timings_ms),
                "assets": {
                    "images": [
                        serialize_image_asset(image)
                        for image in parsed_document.images
                    ],
                    "tables": [
                        serialize_table_asset(table)
                        for table in parsed_document.tables
                    ],
                },
            }
            updated_document = self.document_service.save_document(updated_document)

            logger.info(
                "Document processed: document_id=%s parser=%s chunks=%s indexed=%s total_ms=%s phases=%s",
                document_id,
                parser_name,
                parsed_document.chunk_count,
                indexed_chunk_count,
                duration_ms,
                phase_timings_ms,
            )

            return ProcessingResult(
                document=updated_document,
                parsed_document=parsed_document,
                indexed_chunk_count=indexed_chunk_count,
                duration_ms=duration_ms,
                warnings=list(parsed_document.warnings),
                metadata={
                    "collection_name": collection_name,
                    "parser": parser_name,
                    "dedup": dedup_stats,
                    "phase_timings_ms": dict(phase_timings_ms),
                },
            )
        except Exception as exc:
            duration_ms = int((perf_counter() - overall_started) * 1000)
            failed_document = self.document_service.get_document(document_id) or document
            failed_document.processing_time_ms = duration_ms
            failed_document.parser_version = parser_name or failed_document.parser_version
            failed_document.asset_dir = str(working_asset_dir)
            failed_document.metadata = {
                **failed_document.metadata,
                "dedup": dedup_stats,
                "phase_timings_ms": dict(phase_timings_ms),
            }
            failed_document = self.document_service.save_document(failed_document)
            self.document_service.update_status(
                document_id,
                DocumentStatus.FAILED,
                error_message=str(exc),
            )
            logger.exception(
                "Document processing failed: document_id=%s workspace_id=%s phases=%s",
                document_id,
                workspace_id,
                phase_timings_ms,
            )
            raise
        finally:
            self.embedding_service.cleanup()

    def delete_document(self, document_id: str) -> bool:
        document = self.document_service.get_document(document_id)
        if document is None:
            return False

        workspace = self.workspace_service.get_workspace(document.workspace_id)
        collection_name = (
            workspace.collection_name.strip()
            if workspace and workspace.collection_name
            else str(document.metadata.get("collection_name", "")).strip()
        )
        if collection_name:
            self.vector_service.delete_document(
                workspace_collection=collection_name,
                document_id=document.document_id,
            )

        deleted = self.document_service.delete_document(document_id)
        if not deleted:
            return False

        if workspace and collection_name:
            remaining_documents = self.document_service.list_documents(document.workspace_id)
            if not remaining_documents:
                self.vector_service.delete_workspace_collection(collection_name)

        return True

    @staticmethod
    def _inspect_and_select_parser(
        processor: UnifiedDocumentProcessor,
        file_path: str,
    ):
        profile = processor.inspect_document(file_path)
        parser = processor.get_parser(profile)
        return profile, parser

    async def _index_parsed_document(
        self,
        *,
        parsed_document: ParsedDocument,
        collection_name: str,
        document_name: str,
    ) -> int:
        batch_size = self.settings.model.embedding_batch_size
        total_inserted = 0

        self.vector_service.delete_document(
            workspace_collection=collection_name,
            document_id=parsed_document.document_id,
        )

        for batch in batched(parsed_document.chunks, batch_size):
            texts = [chunk_text(chunk) for chunk in batch]
            embeddings = await self.embedding_service.encode_async(
                texts,
                batch_size=batch_size,
            )
            total_inserted += await self.vector_service.async_upsert_document_chunks(
                workspace_collection=collection_name,
                document_name=document_name,
                chunks=batch,
                embeddings=embeddings,
            )

        return total_inserted
