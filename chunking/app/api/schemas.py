from datetime import datetime
from typing import Any, List, Tuple, Optional, Union, Dict
from pydantic import BaseModel, Field

class User(BaseModel):
    username: str
    
class UserInDB(User):
    hashed_password: str
    
class Token(BaseModel):
    access_token: str
    token_type: str

class ChunkMetadata(BaseModel):
    source_file: str
    page: Optional[int] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    pages: Optional[str] = None
    table_number: Optional[int] = None
    bbox: Optional[List[float]] = None
    filename: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    format: Optional[str] = None
    image_link: Optional[str] = None
    base64: Optional[str] = None
    hash: Optional[str] = None
    length: Optional[int] = None

class DocumentChunk(BaseModel):
    chunk_id: int
    type: str  # 'text', 'table', 'image'
    title: str
    content: str
    metadata: ChunkMetadata

class ChunkingResult(BaseModel):
    pdf_file: Optional[str] = None
    doc_file: Optional[str] = None
    total_chunks: int
    chunks_by_type: Dict[str, int]
    chunks: List[DocumentChunk]


class WorkspaceCreate(BaseModel):
    name: str = Field(..., description="Tên workspace.")
    collection_name: Optional[str] = Field(
        None,
        description="Collection slug cố định cho workspace. Nếu bỏ trống sẽ tự sinh.",
    )
    metadata: Dict[str, Any] = Field(default_factory=dict)


class WorkspaceResponse(BaseModel):
    workspace_id: str
    name: str
    collection_name: str
    created_at: datetime
    updated_at: datetime
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentResponse(BaseModel):
    document_id: str
    workspace_id: str
    original_filename: str
    stored_path: str
    file_type: str
    status: str
    chunk_count: int
    page_count: int
    image_count: int
    table_count: int
    parser_version: Optional[str] = None
    processing_time_ms: int
    asset_dir: Optional[str] = None
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentSummaryResponse(BaseModel):
    document_id: str
    workspace_id: str
    name: str
    point_count: int
    image_count: int
    table_count: int
    text_count: int

# ── System Prompt Schemas ────────────────────────────────────────
class SystemPromptCreate(BaseModel):
    """Schema tạo system prompt mới."""
    id: Optional[str] = Field(None, description="ID tùy chọn. Nếu không truyền sẽ tự sinh dạng sp_xxxxxxxx.", example="pccc_expert")
    name: str = Field(..., description="Tên system prompt.", example="Chuyên gia PCCC")
    description: str = Field(..., description="Mô tả ngắn về prompt.", example="Prompt cho chatbot tư vấn PCCC")
    prompt: str = Field(..., description="Nội dung system prompt (chỉ phần persona/hướng dẫn, không cần thêm template).", example="Bạn là chuyên gia phòng cháy chữa cháy. Trả lời chính xác dựa trên tài liệu.")

class SystemPromptResponse(BaseModel):
    """Schema trả về system prompt."""
    id: str
    name: str
    description: str
    prompt: str
    created_at: str
    is_default: bool = False


class SystemPromptListResponse(BaseModel):
    """Schema trả về danh sách system prompt rút gọn."""
    id: str
    name: str
    description: str
    created_at: str
    is_default: bool = False

# ── Chat Schemas ─────────────────────────────────────────────────
class ChatRequest(BaseModel):
    """Model cho dữ liệu đầu vào của request."""
    question: str = Field(..., description="Câu hỏi của người dùng.", example="Tỉ lệ thiết kế để nhận được độ nhạy cần thiết khi nổ là như thế nào?")
    workspace_id: Optional[str] = Field(
        None,
        examples=["ws_779e3e04"],
        description="Workspace cần truy vấn. Đây là input được khuyến nghị cho mode chat chuẩn.",
    )
    document_ids: List[str] = Field(
        default_factory=list,
        description="Danh sách document_id cần giới hạn phạm vi truy vấn trong workspace. Có thể dùng cùng workspace_id.",
    )
    collections: Optional[Union[str, List[str]]] = Field(
        None,
        description="Low-level override theo collection name. Chỉ giữ lại để tương thích ngược, không phải input khuyến nghị.",
        example=["my_workspace"],
        deprecated=True,
    )
    system_prompt_id: Optional[str] = Field("rag_answer", description="ID của system prompt cần sử dụng. Mặc định là 'rag_answer'.", example="rag_answer")
    history: List[Tuple[str, str]] = Field(default_factory=list, description="Lịch sử cuộc trò chuyện (user, ai).", example=[("Chào bạn", "Chào bạn, tôi có thể giúp gì cho bạn?")])

class ChatResponse(BaseModel):
    """Model cho dữ liệu trả về của API."""
    answer: str = Field(..., description="Câu trả lời dạng văn bản từ AI.")
    images: List[str] = Field(default_factory=list, description="Danh sách các ảnh (dưới dạng chuỗi base64) được AI chọn để hiển thị.")
    source_collections: List[str] = Field(default_factory=list, description="Danh sách các collection đã được sử dụng để trả lời câu hỏi.")
    source_documents: List[str] = Field(default_factory=list, description="Danh sách document_id đã được dùng để resolve truy vấn.")
    workspace_id: Optional[str] = Field(None, description="Workspace thực tế đã được truy vấn.")
