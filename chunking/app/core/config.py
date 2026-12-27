from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


_candidate_env = Path(__file__).resolve().parent.parent.parent / ".env"
ENV_FILE = str(_candidate_env) if _candidate_env.exists() else ".env"


class AppSettings(BaseModel):
    name: str
    description: str
    version: str
    debug: bool
    base_dir: Path
    data_dir: Path
    cors_origins: list[str]


class QdrantSettings(BaseModel):
    url: str
    timeout: int = 60


class ModelSettings(BaseModel):
    vllm_api_url: str
    vllm_api_key: str
    vllm_model_name: str
    embedding_model_path: str
    embedding_batch_size: int
    embedding_idle_timeout_seconds: int
    reranker_model_path: str
    reranker_idle_timeout_seconds: int
    ocr_page_concurrency: int
    ocr_max_output_tokens: int


class UploadSettings(BaseModel):
    root_dir: Path
    processing_dir: Path
    metadata_db_path: Path


class RetrievalSettings(BaseModel):
    text_chunk_max_chars: int
    text_chunk_overlap_chars: int


class AuthSettings(BaseModel):
    secret_key: str
    algorithm: str
    access_token_expire_minutes: int


class Settings(BaseSettings):
    APP_NAME: str = "RAG Chatbot API"
    APP_DESCRIPTION: str = "API cho chatbot RAG sử dụng LangGraph, vLLM và Qdrant."
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    CORS_ORIGINS: list[str] = Field(default_factory=lambda: ["*"])
    DATA_DIR: Path = Path(__file__).resolve().parent.parent.parent / "data"
    METADATA_DB_PATH: Path = Path(__file__).resolve().parent.parent.parent / "data" / "app_metadata.sqlite3"
    UPLOAD_ROOT_DIR: Path = Path(__file__).resolve().parent.parent.parent / "data" / "uploads"
    PROCESSING_ROOT_DIR: Path = Path(__file__).resolve().parent.parent.parent / "data" / "processing"

    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_TIMEOUT_SECONDS: int = 60

    VLLM_API_URL: str = "http://localhost:8000/v1"
    VLLM_API_KEY: str = "abc"
    VLLM_MODEL_NAME: str = "gemma4"

    EMBEDDING_MODEL_PATH: str = "models/vietnamese_embedding"
    EMBEDDING_BATCH_SIZE: int = 8
    EMBEDDING_IDLE_TIMEOUT_SECONDS: int = 600

    RERANKER_MODEL_PATH: str = "./models/Vietnamese_Reranker"
    RERANKER_IDLE_TIMEOUT_SECONDS: int = 600
    # Truncate reranker inputs. The checkpoint allows 8192 tokens and sentence-transformers pads a
    # batch to its longest text, so one very long chunk (e.g. a large table) made every candidate
    # cost 8192 tokens: ~4.5 min per query on CPU. 512 is the usual reranker input length.
    RERANKER_MAX_SEQ_LENGTH: int = 512
    # How the reranker checkpoint is used. AITeamVN/Vietnamese_Reranker is a cross-encoder
    # (bge-reranker-v2-m3 family): it scores a (question, passage) pair. "bi_encoder" is the
    # original behaviour (encode both sides separately, cosine), kept as the default;
    # "cross_encoder" uses the checkpoint as trained; "none" keeps the vector-search order.
    RERANKER_MODE: str = "bi_encoder"
    # Candidate search before the reranker. "dense" is the original behaviour (Qdrant vector
    # search only); "hybrid" adds BM25 keyword search (pyvi words) and merges both lists by
    # Reciprocal Rank Fusion, so exact names/codes the embedding misses can still be found.
    RETRIEVAL_MODE: str = "dense"
    HYBRID_RRF_K: int = 60
    # Text questions search TEXT+TABLE chunks only (original). True also searches the image
    # chunks' generated descriptions, which often hold the only text about a screen or form.
    TEXT_SEARCH_INCLUDE_IMAGES: bool = False
    # How a question is routed. "llm" (original): an LLM call with prompts/router.txt picks
    # rag / rag_with_images / general. Its examples are domain-specific, and on other documents
    # the 7B model sends in-scope questions ("thời gian thử việc tối đa?") to "general", which
    # answers from memory without retrieval. "rules": only greetings/small talk go to general,
    # image requests to rag_with_images, everything else to rag; no LLM call.
    ROUTER_MODE: str = "llm"
    # Chunks put into the text-RAG prompt. Fewer chunks = shorter LLM prefill (first token sooner).
    TEXT_TOP_K: int = 5
    # Long spoken questions (a caller telling a story before asking) are rewritten by the LLM into
    # one or two short questions, used for retrieval and in the answer prompt. Questions with at
    # least this many words are rewritten; 0 disables it (original behaviour). One extra LLM call.
    QUERY_REWRITE_MIN_WORDS: int = 0
    # Also show the original words in the answer prompt, under the rewritten question. Off: on real
    # callers' questions the story pulled the 7B model back to refusing (docs/ARCHITECTURE.md in the repository root).
    QUERY_REWRITE_KEEP_ORIGINAL: bool = False
    # Second try for a refused question. A strict prompt and few passages make a small model refuse
    # when the caller's everyday words differ from the document's, or the right passage is just
    # below TEXT_TOP_K. If the answer is REFUSAL_TEXT, the documents are searched again with
    # REFUSAL_RETRY_TOP_K passages and asked with this system prompt. Other answers are not
    # touched. "" disables it (original behaviour). Text route only.
    REFUSAL_RETRY_PROMPT_ID: str = ""
    REFUSAL_RETRY_TOP_K: int = 8
    REFUSAL_RETRY_MAX_CHARS: int = 12000
    REFUSAL_TEXT: str = "Xin lỗi, tài liệu hiện có không có thông tin này"
    # System prompt for greetings and small talk (the "general" route). "" uses the request's own
    # prompt (original); a documents-only prompt answers "xin chào" with the refusal sentence.
    SMALL_TALK_PROMPT_ID: str = ""
    OCR_PAGE_CONCURRENCY: int = 2
    OCR_MAX_OUTPUT_TOKENS: int = 2048
    TEXT_CHUNK_MAX_CHARS: int = 2200
    TEXT_CHUNK_OVERLAP_CHARS: int = 200

    SECRET_KEY: str = "a_very_secret_key_for_development_only"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def app(self) -> AppSettings:
        return AppSettings(
            name=self.APP_NAME,
            description=self.APP_DESCRIPTION,
            version=self.APP_VERSION,
            debug=self.DEBUG,
            base_dir=self.BASE_DIR,
            data_dir=self.DATA_DIR,
            cors_origins=self.CORS_ORIGINS,
        )

    @property
    def qdrant(self) -> QdrantSettings:
        return QdrantSettings(
            url=self.QDRANT_URL,
            timeout=self.QDRANT_TIMEOUT_SECONDS,
        )

    @property
    def model(self) -> ModelSettings:
        return ModelSettings(
            vllm_api_url=self.VLLM_API_URL,
            vllm_api_key=self.VLLM_API_KEY,
            vllm_model_name=self.VLLM_MODEL_NAME,
            embedding_model_path=self.EMBEDDING_MODEL_PATH,
            embedding_batch_size=self.EMBEDDING_BATCH_SIZE,
            embedding_idle_timeout_seconds=self.EMBEDDING_IDLE_TIMEOUT_SECONDS,
            reranker_model_path=self.RERANKER_MODEL_PATH,
            reranker_idle_timeout_seconds=self.RERANKER_IDLE_TIMEOUT_SECONDS,
            ocr_page_concurrency=self.OCR_PAGE_CONCURRENCY,
            ocr_max_output_tokens=self.OCR_MAX_OUTPUT_TOKENS,
        )

    @property
    def upload(self) -> UploadSettings:
        return UploadSettings(
            root_dir=self.UPLOAD_ROOT_DIR,
            processing_dir=self.PROCESSING_ROOT_DIR,
            metadata_db_path=self.METADATA_DB_PATH,
        )

    @property
    def retrieval(self) -> RetrievalSettings:
        return RetrievalSettings(
            text_chunk_max_chars=self.TEXT_CHUNK_MAX_CHARS,
            text_chunk_overlap_chars=self.TEXT_CHUNK_OVERLAP_CHARS,
        )

    @property
    def auth(self) -> AuthSettings:
        return AuthSettings(
            secret_key=self.SECRET_KEY,
            algorithm=self.ALGORITHM,
            access_token_expire_minutes=self.ACCESS_TOKEN_EXPIRE_MINUTES,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
