from functools import lru_cache

from app.core.config import Settings, get_settings
from app.repositories import (
    SQLiteDocumentRepository,
    SQLiteMetadataStore,
    SQLiteWorkspaceRepository,
)
from app.repositories.interfaces import DocumentRepository, WorkspaceRepository
from app.services.document.asset_service import AssetService
from app.services.document.chunk_dedup_service import ChunkDedupService
from app.services.document.document_processing_service import DocumentProcessingService
from app.services.document.document_service import DocumentService
from app.services.ml.embedding_service import EmbeddingService
from app.services.ml.reranker_service import RerankerService
from app.services.prompt.system_prompt_service import (
    SystemPromptService,
    get_system_prompt_service as _get_system_prompt_service,
)
from app.services.retrieval.chat_service import ChatService
from app.services.retrieval.retriever_service import RetrieverService
from app.services.vector import QdrantVectorService
from app.services.vector.vector_interfaces import VectorService
from app.services.workspace.workspace_index_migration_service import WorkspaceIndexMigrationService
from app.services.workspace.workspace_service import WorkspaceService


def get_app_settings() -> Settings:
    return get_settings()


@lru_cache
def get_metadata_store() -> SQLiteMetadataStore:
    settings = get_settings()
    return SQLiteMetadataStore(settings.upload.metadata_db_path)


@lru_cache
def get_workspace_repository() -> WorkspaceRepository:
    return SQLiteWorkspaceRepository(get_metadata_store())


@lru_cache
def get_document_repository() -> DocumentRepository:
    return SQLiteDocumentRepository(get_metadata_store())


@lru_cache
def get_vector_service() -> VectorService:
    settings = get_settings()
    return QdrantVectorService(url=settings.qdrant.url)


@lru_cache
def get_embedding_service() -> EmbeddingService:
    settings = get_settings()
    return EmbeddingService(
        model_path=settings.model.embedding_model_path,
        idle_timeout_seconds=settings.model.embedding_idle_timeout_seconds,
    )


@lru_cache
def get_reranker_service() -> RerankerService:
    settings = get_settings()
    return RerankerService(
        model_path=settings.model.reranker_model_path,
        idle_timeout_seconds=settings.model.reranker_idle_timeout_seconds,
    )


@lru_cache
def get_workspace_service() -> WorkspaceService:
    return WorkspaceService(get_workspace_repository())


@lru_cache
def get_document_service() -> DocumentService:
    return DocumentService(get_document_repository())


def get_system_prompt_service() -> SystemPromptService:
    return _get_system_prompt_service()


@lru_cache
def get_asset_service() -> AssetService:
    return AssetService(get_document_service())


@lru_cache
def get_retriever_service() -> RetrieverService:
    return RetrieverService(
        embedding_service=get_embedding_service(),
        vector_service=get_vector_service(),
        reranker_service=get_reranker_service(),
        asset_service=get_asset_service(),
    )


@lru_cache
def get_chunk_dedup_service() -> ChunkDedupService:
    return ChunkDedupService()


@lru_cache
def get_document_processing_service() -> DocumentProcessingService:
    return DocumentProcessingService(
        settings=get_settings(),
        workspace_service=get_workspace_service(),
        document_service=get_document_service(),
        vector_service=get_vector_service(),
        embedding_service=get_embedding_service(),
        chunk_dedup_service=get_chunk_dedup_service(),
    )


def get_document_ingestion_service() -> DocumentProcessingService:
    return get_document_processing_service()


@lru_cache
def get_chat_service() -> ChatService:
    return ChatService(
        system_prompt_service=get_system_prompt_service(),
        workspace_service=get_workspace_service(),
        document_service=get_document_service(),
    )


def initialize_metadata_store() -> None:
    store = get_metadata_store()
    store.initialize()


@lru_cache
def get_workspace_index_migration_service() -> WorkspaceIndexMigrationService:
    return WorkspaceIndexMigrationService(
        workspace_service=get_workspace_service(),
        document_service=get_document_service(),
        vector_service=get_vector_service(),
    )


def migrate_legacy_workspace_indexes() -> dict[str, int]:
    return get_workspace_index_migration_service().migrate_legacy_indexes()


def shutdown_model_services() -> None:
    get_embedding_service().shutdown()
    get_reranker_service().shutdown()
