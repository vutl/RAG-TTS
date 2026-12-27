# Chunking Backend Architecture

Tài liệu này mô tả kiến trúc hiện tại của backend trong thư mục `chunking/`, tập trung vào các phần quan trọng nhất:

- mô hình dữ liệu `workspace` / `document`
- luồng ingest và xử lý document
- parser và processing phases
- cách lưu trữ ở SQLite, filesystem và Qdrant
- luồng chat / retrieval
- asset flow cho ảnh và bảng
- cleanup memory cho model local
- các API quan trọng để vận hành hệ thống

Tài liệu bám theo code hiện tại, không mô tả kiến trúc tương lai chưa triển khai.

Phần gốc do team RAG ở ATIN xây dựng. Những thay đổi thêm sau đó được tóm tắt ở [mục 20](#20-thay-đổi-sau-bản-atin); bảng đầy đủ kèm số đo nằm trong [docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md#changes-to-the-bundled-rag-service-chunking) của repo.

## 1. Mục tiêu hệ thống

Backend này là một hệ RAG cho tài liệu tiếng Việt. Hệ thống cần:

- upload tài liệu theo từng workspace
- parse tài liệu thành chunk có cấu trúc
- index chunk vào Qdrant
- lưu metadata document/workspace riêng ngoài vector DB
- hỗ trợ chat dựa trên collection đã index
- hỗ trợ asset ảnh/bảng mà không nhét blob nặng vào Qdrant payload

## 2. Thành phần chính

Các package quan trọng:

- `app/api`
  - FastAPI routes, request/response schema, dependency wiring
- `app/core`
  - config, provider, app wiring
- `app/services`
  - orchestration và các service nghiệp vụ, chia theo `document`, `ml`, `prompt`, `retrieval`, `vector`, `workspace`
- `app/ingestion`
  - parser, document processor, PDF/DOCX/TXT pipeline
- `app/bot`
  - LangGraph workflow, retrieval node, answer generation node
- `app/repositories`
  - metadata persistence cho workspace/document
- `app/domain`
  - các type nội bộ như `DocumentRecord`, `ParsedDocument`, `ParsedChunk`

## 3. Mô hình dữ liệu nghiệp vụ

### 3.1 Workspace

`workspace` là nhóm tài liệu logic.

Ví dụ:

- `PCCC Nha May A`
- `Chinh Sach Bao Hiem`
- `Tai Lieu Van Hanh Kho`

Một workspace có:

- `workspace_id`
- `name`
- `collection_name`
- `metadata`

Code liên quan:

- [app/domain/types.py](../app/domain/types.py)
- [app/services/workspace/workspace_service.py](../app/services/workspace/workspace_service.py)
- [app/repositories/sqlite_metadata.py](../app/repositories/sqlite_metadata.py)

### 3.2 Document

Mỗi file upload tạo ra một `document`.

Document có các trường quan trọng:

- `document_id`
- `workspace_id`
- `original_filename`
- `stored_path`
- `file_type`
- `status`
- `chunk_count`
- `page_count`
- `image_count`
- `table_count`
- `parser_version`
- `processing_time_ms`
- `asset_dir`
- `error_message`
- `metadata`

`status` hiện tại:

- `uploaded`
- `parsing`
- `indexing`
- `indexed`
- `failed`

### 3.3 ParsedDocument / ParsedChunk

Sau khi parse, nội dung được quy về `ParsedDocument`.

`ParsedDocument` gồm:

- `chunks`
- `images`
- `tables`
- `page_count`
- `warnings`
- `stats`

`ParsedChunk` là đơn vị dùng để index:

- `chunk_id`
- `document_id`
- `workspace_id`
- `chunk_type`
- `title`
- `content`
- `page_no` hoặc `page_start/page_end`
- `heading_path`
- `image_refs`
- `table_refs`
- `extra_metadata`

## 4. Storage model hiện tại

Hệ thống hiện dùng 3 lớp storage.

### 4.1 SQLite metadata store

Dùng để lưu:

- workspace
- document
- status xử lý
- metadata xử lý
- asset catalog

Không phụ thuộc vào Qdrant để biết document nào đang có.

Code:

- [app/repositories/sqlite_metadata.py](../app/repositories/sqlite_metadata.py)

### 4.2 Filesystem

Upload và artifact được lưu trên disk:

- file source gốc sau upload
- `parsed.json`
- thư mục asset ảnh
- system prompt (`system_prompts.json`)

Vị trí gốc (thư mục `data/` được tạo khi chạy, không có trong Git):

- `data/uploads/...`
- `data/processing/...`
- `data/app_metadata.sqlite3`

Config:

- [app/core/config.py](../app/core/config.py)

### 4.3 Qdrant

Qdrant dùng để lưu vector chunk và payload tìm kiếm.

Lưu ý kiến trúc hiện tại:

- collection được namespace theo workspace
- `workspace.collection_name` là tên collection thật trong Qdrant
- nhiều document có thể cùng nằm trong một workspace collection
- reindex/xóa document được thực hiện bằng filter theo `document_id`

Đây là storage model hiện tại sau Phase 11.

## 5. Luồng upload / ingest tổng thể

### 5.1 Entry point API

Endpoint chính:

- `POST /documents/upload`

Route:

- [app/api/routes/document.py](../app/api/routes/document.py)

Input:

- `file`
- `workspace_id` hoặc `workspace_name`
- `min_length`

### 5.2 Luồng từ request tới index

Luồng hiện tại:

```text
Client upload file
  ->
FastAPI route /documents/upload
  ->
resolve workspace
  ->
ghi file tạm
  ->
DocumentProcessingService.process_file(...)
  ->
register DocumentRecord
  ->
process_document(...)
  ->
inspect
  ->
parse
  ->
dedup
  ->
persist parsed output
  ->
ensure Qdrant collection
  ->
embed + upsert
  ->
mark document indexed
```

Service trung tâm:

- [app/services/document/document_processing_service.py](../app/services/document/document_processing_service.py)

## 6. DocumentProcessingService

Đây là orchestration service chính của hệ thống.

Nhiệm vụ:

- nhận file đã upload
- tạo metadata document
- chọn parser
- chạy parse
- dedup chunk
- persist output trung gian
- tạo collection nếu cần
- embed và index
- cập nhật status và timing

### 6.1 Các phase hiện tại

Service đang ghi timing theo từng phase:

- `inspect`
- `parse`
- `dedup`
- `persist`
- `ensure_collection`
- `index`

Response upload hiện trả:

- `indexed_chunk_count`
- `duration_ms`
- `dedup`
- `phase_timings_ms`
- `warnings`

### 6.2 Ý nghĩa từng phase

`inspect`

- xác định file type
- với PDF: đoán có text layer hay là scanned PDF
- chọn parser phù hợp

`parse`

- parser biến file thành `ParsedDocument`
- đây là phase nặng nhất, đặc biệt với PDF có bảng/ảnh

`dedup`

- loại chunk rỗng, quá ngắn, trùng exact, near-duplicate

`persist`

- ghi lại `parsed.json` đã sanitize

`ensure_collection`

- tạo collection Qdrant của workspace nếu chưa có

`index`

- embedding chunk
- upsert point vào Qdrant

### 6.3 Error path

Nếu có lỗi:

- document được cập nhật `status = failed`
- `error_message` được lưu
- `processing_time_ms` vẫn được ghi
- `phase_timings_ms` một phần vẫn được giữ trong metadata

## 7. Parser architecture

### 7.1 DocumentInspector

`DocumentInspector` chịu trách nhiệm:

- nhận diện extension
- với PDF, kiểm tra text layer
- quyết định parser key

Ví dụ:

- `.pdf` có text layer -> parser PDF text
- `.pdf` scan -> parser OCR / Docling
- `.docx` -> Docx parser
- `.txt` -> Txt parser

Code:

- [app/ingestion/inspector.py](../app/ingestion/inspector.py)

### 7.2 UnifiedDocumentProcessor

`UnifiedDocumentProcessor` là lớp trung gian chọn parser và chạy parser.

Nó không còn là orchestration nghiệp vụ chính; orchestration thật nằm ở `DocumentProcessingService`.

Code:

- [app/ingestion/document_processor.py](../app/ingestion/document_processor.py)

### 7.3 Parser cụ thể

Các parser chính:

- PDF text parser
- PDF scan parser
- DOCX parser
- TXT parser

Mỗi parser cuối cùng đều trả về `ParsedDocument`.

## 8. PDF ingest hiện tại

PDF parse hiện là phần nặng nhất.

### 8.1 Với PDF có text layer

Flow cơ bản:

- trích bảng
- trích ảnh
- trích text theo heading
- merge/split thành chunk (tối đa 2200 ký tự, overlap 200)

Trích bảng PDF cần `camelot-py`, hiện bị comment trong `requirements.txt`. Khi không có camelot, bước này được bỏ qua và chữ trong bảng vẫn nằm trong text.

Điểm quan trọng:

- file PDF chỉ mở một lần bằng `fitz.open(...)`
- nhưng nhiều phần logic vẫn đọc page theo nhiều lượt
- chi phí lớn nhất thường đến từ:
  - table extraction
  - image extraction
  - image summary

### 8.2 Với scanned PDF

Flow dùng parser khác.

Mục tiêu là không ép scanned PDF chạy chung đường với PDF text.

## 9. Dedup logic

`ChunkDedupService` chạy giữa parse và index.

Code:

- [app/services/document/chunk_dedup_service.py](../app/services/document/chunk_dedup_service.py)

Các loại bị loại:

- chunk rỗng
- text chunk quá ngắn
- exact duplicate
- near-duplicate cho text dài

Stats hiện có:

- `input`
- `output`
- `noise_removed`
- `exact_removed`
- `near_removed`

Stats được lưu ở:

- `parsed_document.stats["dedup"]`
- `document.metadata["dedup"]`
- response upload

## 10. Asset model cho ảnh và bảng

### 10.1 Mục tiêu

Không nhét `base64` ảnh vào payload Qdrant.

Thay vào đó:

- Qdrant chỉ giữ `image_refs` / `table_refs`
- metadata document giữ catalog của asset
- file ảnh thật nằm trên disk

### 10.2 Asset catalog

Trong `document.metadata["assets"]` hiện có:

- `images`
- `tables`

Mỗi image asset có thể gồm:

- `image_id`
- `page_no`
- `file_path`
- `caption`
- `width`
- `height`
- `mime_type`
- `metadata`

### 10.3 AssetService

`AssetService` chịu trách nhiệm:

- resolve image theo `document_id + image_id`
- tìm file ảnh thật trên disk
- encode `base64` khi response layer cần

Code:

- [app/services/document/asset_service.py](../app/services/document/asset_service.py)

### 10.4 Kết quả của Phase 8

Trước đây:

- Qdrant payload chứa `base64`

Hiện tại:

- Qdrant payload đã được sanitize
- `base64` được tạo ở response/retrieval layer nếu thật sự cần

## 11. Qdrant payload hiện tại

Một point hiện tại có payload ở mức khái niệm như sau:

```json
{
  "chunk_id": "...",
  "chunk_index": 1,
  "type": "text",
  "chunk_type": "text",
  "title": "...",
  "content": "...",
  "document_id": "...",
  "document_name": "...",
  "workspace_id": "...",
  "collection_name": "...",
  "page_no": 3,
  "page_start": 3,
  "page_end": 4,
  "heading_path": ["..."],
  "image_refs": ["image_xxx"],
  "table_refs": ["table_xxx"],
  "source_file": "...",
  "metadata": {}
}
```

Lưu ý:

- asset nặng đã bị loại khỏi `metadata`
- `image_refs` và `table_refs` vẫn được giữ để downstream dùng
- `chunk_type` là field chuẩn hiện tại; `type` được giữ để tương thích ngược

## 12. Luồng chat / retrieval

### 12.1 Chat API

Endpoint:

- `POST /chat`

Input được khuyến nghị:

- `workspace_id`
- `document_ids`

Trong đó:

- `workspace_id` và `document_ids` là mode nghiệp vụ đúng hơn
- `collections` chỉ là backward compatibility / low-level mode, không nên gợi ý như đường dùng ban đầu

### 12.2 ChatService

`ChatService` là lớp resolve request chat thành target collection thực tế.

Nó làm:

- lấy system prompt theo `system_prompt_id`
- nếu request có `workspace_id` hoặc `document_ids`, nó map sang document đã `indexed`
- resolve `workspace.collection_name`
- build danh sách workspace collection để query
- gọi LangGraph (`POST /chat`), hoặc stream token (`POST /chat?stream=true`)

Nếu `system_prompt_id` không tồn tại, API trả lỗi. Khi khởi động lần đầu, hệ thống chỉ tạo sẵn hai prompt: `rag_answer` và `general`.

Code:

- [app/services/retrieval/chat_service.py](../app/services/retrieval/chat_service.py)

### 12.3 LangGraph

Graph hiện chia các node chính:

- router
- retrieve text
- retrieve image
- generate answer
- general answer

Vai trò:

- router quyết định hướng đi
- retrieval lấy context
- generation tạo câu trả lời

Router có hai chế độ (`ROUTER_MODE`): `llm` (mặc định, gọi LLM để phân loại) và `rules` (chỉ câu chào hỏi, không kèm câu hỏi, vào `general`, câu hỏi về ảnh vào `rag_with_images`, còn lại vào `rag`; không gọi LLM).

Khi `stream=true`, [app/bot/streaming.py](../app/bot/streaming.py) chạy cùng các node theo cùng thứ tự router → retrieve, rồi stream trực tiếp từng token của LLM. Đường này không đi qua graph đã compile, nên nếu sửa thứ tự trong `graph.py` thì phải sửa cả `streaming.py`.

### 12.4 Retrieval text

Flow:

- viết lại câu hỏi dài thành câu ngắn, nếu bật `QUERY_REWRITE_MIN_WORDS`
- embedding câu hỏi
- query `VectorService`, lấy 15 chunk gần nhất
- nếu `RETRIEVAL_MODE=hybrid`: tìm thêm 15 chunk bằng BM25 ([lexical_index.py](../app/services/retrieval/lexical_index.py)) rồi gộp hai danh sách bằng RRF (k = 60)
- rerank theo `RERANKER_MODE`
- fallback về thứ tự trước rerank nếu reranker lỗi
- lấy `TEXT_TOP_K` chunk đầu (mặc định 5), format thành context string
- nếu bật `REFUSAL_RETRY_PROMPT_ID` và câu trả lời là câu từ chối (`REFUSAL_TEXT`): tìm lại một lần với `REFUSAL_RETRY_TOP_K` chunk (mặc định 8) và hỏi lại bằng system prompt đó; các câu trả lời khác không bị ảnh hưởng. Khi vượt `REFUSAL_RETRY_MAX_CHARS`, chunk có điểm vector thấp bị bỏ trước

Lưu ý kiến trúc:

- retrieval runtime không gọi `QdrantClient` trực tiếp
- `app/services/vector/qdrant_vector_service.py` là nơi duy nhất bọc API Qdrant trong runtime chính

### 12.5 Retrieval image

Flow:

- query image chunk qua `VectorService`
- lấy `image_refs`
- resolve asset qua `AssetService`
- encode `base64` nếu cần trả ảnh

Điểm quan trọng:

- image retrieval hiện không còn phụ thuộc vào việc Qdrant phải chứa `base64`
- vẫn có fallback cho payload legacy cũ nếu còn tồn tại

## 13. Reranker và fallback

Reranker không còn dùng global model trực tiếp trong retrieval như trước.

Hiện tại:

- `RERANKER_MODE=bi_encoder` (mặc định, hành vi gốc): encode câu hỏi và chunk riêng rồi so cosine. Checkpoint `Vietnamese_Reranker` là cross-encoder, nên chế độ này bỏ mất phần chấm điểm và cho kết quả kém
- `RERANKER_MODE=cross_encoder`: dùng checkpoint đúng cách
- `RERANKER_MODE=none`: giữ nguyên thứ tự trước rerank (demo giọng nói dùng chế độ này)
- nếu reranker lỗi hoặc thiếu model path, hệ thống fallback về thứ tự trước rerank

Điều này giúp:

- API không chết vì thiếu reranker
- context vẫn có thể được lấy

## 14. Memory model cho embedding và reranker

### 14.1 Embedding model

Embedding dùng `SentenceTransformer` local.

Hiện tại có 2 cơ chế tránh giữ memory quá lâu:

- cleanup chủ động sau khi xử lý xong một document trong `DocumentProcessingService`
- idle unload sau 10 phút không dùng (`EMBEDDING_IDLE_TIMEOUT_SECONDS`)

### 14.2 Reranker model

Reranker có service riêng và cũng unload sau 10 phút idle (`RERANKER_IDLE_TIMEOUT_SECONDS`).

### 14.3 Tại sao cần cơ chế này

Trong API server:

- nếu upload liên tục nhiều file, embedding model có thể làm RAM/VRAM tăng tích lũy
- nếu giữ model nóng mãi, `nvidia-smi` sẽ thấy process giữ GPU memory lâu

Thiết kế hiện tại cân bằng giữa:

- hiệu năng
- tránh memory cộng dồn

## 15. API quan trọng

### 15.1 Workspace

- `POST /workspaces`
- `GET /workspaces`
- `GET /workspaces/{workspace_id}`
- `DELETE /workspaces/{workspace_id}`
- `GET /workspaces/{workspace_id}/documents`

### 15.2 Document

- `POST /documents/upload`
- `GET /documents`
- `GET /documents/{document_id}`
- `DELETE /documents/{document_id}`

### 15.3 Chat

- `POST /chat`
- `POST /chat?stream=true` (server-sent events, từng token)

### 15.4 System prompt

- `GET /system-prompts`
- `GET /system-prompts/{prompt_id}`
- `POST /system-prompts`
- `DELETE /system-prompts/{prompt_id}`

## 16. Gợi ý sử dụng thực tế

### 16.1 Quy trình chuẩn

```text
1. Tạo workspace
2. Upload file vào workspace
3. Kiểm tra document status
4. Chat bằng workspace_id
```

### 16.2 Khi nào dùng workspace_id

Dùng khi:

- muốn search trên toàn bộ tài liệu của một nhóm
- muốn API theo đúng domain model

### 16.3 Khi nào dùng document_ids

Dùng khi:

- chỉ muốn giới hạn truy vấn vào vài tài liệu cụ thể trong một workspace

### 16.4 Khi nào dùng collections

Chỉ nên dùng khi:

- gọi low-level theo workspace collection name
- cần tương thích ngược với API cũ

## 17. Hạn chế hiện tại

Các điểm cần biết của kiến trúc hiện tại:

- có hai đường chat (LangGraph và streaming) phải giữ đồng bộ bằng tay
- các route `/chat`, `/documents`, `/workspaces` chưa yêu cầu đăng nhập; phần JWT mới là ví dụ với danh sách user trong RAM
- index BM25 nằm trong RAM và chỉ dựng lại khi số chunk trong collection thay đổi
- PDF parse còn khá nặng, đặc biệt nếu nhiều bảng/ảnh
- DOCX image summary cũng có thể làm `parse` chậm nếu tài liệu có nhiều ảnh
- image summary có thể là bottleneck lớn trong `parse`

## 18. Phase đã phản ánh trong code hiện tại

Nhìn theo plan:

- Phase 1: phần lớn route/service boundary đã rõ hơn
- Phase 2: config và provider đã typed hơn
- Phase 3: type nội bộ đã có
- Phase 4: metadata store cho workspace/document đã có
- Phase 5-6: parser-based ingest đã có
- Phase 8: asset/reference model đã được đưa vào runtime
- Phase 9: dedup đã có
- Phase 10: document processing orchestration đã có
- Phase 11: workspace-based Qdrant layout đã là storage model chính
- Phase 12: vector store abstraction đã là codepath chính

`app/utils/RRF_retrieval.py` và `app/utils/hybrid_retrieval.py` chỉ còn được script đánh giá dùng. Runtime dùng `retriever_service.py` và `lexical_index.py`.

## 19. File tham chiếu quan trọng nhất

Nếu cần đọc code nhanh, nên bắt đầu từ:

- [app/api/main.py](../app/api/main.py)
- [app/api/routes/document.py](../app/api/routes/document.py)
- [app/api/routes/chat.py](../app/api/routes/chat.py)
- [app/api/routes/workspace.py](../app/api/routes/workspace.py)
- [app/services/document/document_processing_service.py](../app/services/document/document_processing_service.py)
- [app/services/retrieval/chat_service.py](../app/services/retrieval/chat_service.py)
- [app/services/document/asset_service.py](../app/services/document/asset_service.py)
- [app/services/document/chunk_dedup_service.py](../app/services/document/chunk_dedup_service.py)
- [app/ingestion/document_processor.py](../app/ingestion/document_processor.py)
- [app/domain/types.py](../app/domain/types.py)

## 20. Thay đổi sau bản ATIN

Mỗi thay đổi có biến cấu hình, và giá trị mặc định giữ hành vi gốc, trừ các lỗi rõ ràng.

| Thay đổi | Vì sao | Biến / file |
|---|---|---|
| Stream token thật | Bản cũ chờ có đủ câu trả lời rồi mới cắt thành từng chữ | `app/bot/streaming.py` |
| Hybrid retrieval | Dense search hay trượt tên riêng, mã, từ viết tắt | `RETRIEVAL_MODE` |
| Ba chế độ reranker | Cross-encoder từng bị load như bi-encoder | `RERANKER_MODE`, `RERANKER_MAX_SEQ_LENGTH` |
| Router theo luật | Router LLM đẩy nhầm câu trong tài liệu sang nhánh không retrieval | `ROUTER_MODE` |
| Số chunk trong prompt | Prompt ngắn hơn thì token đầu tiên ra sớm hơn | `TEXT_TOP_K` |
| Viết lại câu hỏi dài | Model 7B từ chối khi câu hỏi nằm trong một câu chuyện dài | `QUERY_REWRITE_MIN_WORDS`, `QUERY_REWRITE_KEEP_ORIGINAL` |
| Thử lại một lần sau khi từ chối | Người hỏi dùng lời thường ngày, tài liệu dùng từ ngữ luật; hoặc đoạn đúng nằm ngay dưới `TEXT_TOP_K` | `REFUSAL_RETRY_PROMPT_ID`, `REFUSAL_RETRY_TOP_K`, `REFUSAL_RETRY_MAX_CHARS`, `REFUSAL_TEXT` |
| Prompt riêng cho câu chào hỏi | Prompt "chỉ trả lời theo tài liệu" đáp lại "xin chào" bằng câu từ chối | `SMALL_TALK_PROMPT_ID` |
| Parse PDF văn bản luật | Heading "Chương", "Điều" không được nhận ra; một bộ luật chỉ ra 2 chunk | `app/utils/text_processing.py`, `app/utils/header_detector.py`, `app/ingestion/` |
