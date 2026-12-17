from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from app.core.config import settings
from app.core.providers import (
    get_asset_service as provide_asset_service,
    get_chat_service as provide_chat_service,
    get_document_processing_service as provide_document_processing_service,
    get_document_service as provide_document_service,
    get_embedding_service as provide_embedding_service,
    get_reranker_service as provide_reranker_service,
    get_retriever_service as provide_retriever_service,
    get_vector_service as provide_vector_service,
    get_workspace_service as provide_workspace_service,
)
from app.api.schemas import User
from app.core.security import TokenData
from app.services.document.asset_service import AssetService
from app.services.document.document_processing_service import DocumentProcessingService
from app.services.document.document_service import DocumentService
from app.services.ml.embedding_service import EmbeddingService
from app.services.ml.reranker_service import RerankerService
from app.services.retrieval.chat_service import ChatService
from app.services.retrieval.retriever_service import RetrieverService
from app.services.vector.vector_interfaces import VectorService
from app.services.workspace.workspace_service import WorkspaceService

# Thay thế fake_users_db bằng db thực trong tương lai
fake_users_db = {} 

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="login")


def get_current_user(token: str = Depends(oauth2_scheme)) -> User:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(
            token,
            settings.auth.secret_key,
            algorithms=[settings.auth.algorithm],
        )
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
        token_data = TokenData(username=username)
    except JWTError:
        raise credentials_exception
    
    user = fake_users_db.get(token_data.username)
    if user is None:
        raise credentials_exception
    return User(**user)


def get_vector_service() -> VectorService:
    """Trả về singleton VectorService từ provider layer."""
    return provide_vector_service()


def get_embedding_service() -> EmbeddingService:
    """Trả về singleton EmbeddingService từ provider layer."""
    return provide_embedding_service()


def get_reranker_service() -> RerankerService:
    return provide_reranker_service()


def get_retriever_service() -> RetrieverService:
    return provide_retriever_service()


def get_workspace_service() -> WorkspaceService:
    return provide_workspace_service()


def get_document_service() -> DocumentService:
    return provide_document_service()


def get_document_processing_service() -> DocumentProcessingService:
    return provide_document_processing_service()


def get_chat_service() -> ChatService:
    return provide_chat_service()


def get_asset_service() -> AssetService:
    return provide_asset_service()
