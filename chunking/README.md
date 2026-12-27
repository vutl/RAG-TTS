# Vietnamese Document RAG & Ingestion Pipeline

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109.0+-009688.svg)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_Workflow-red.svg)](https://github.com/langchain-ai/langgraph)
[![Qdrant](https://img.shields.io/badge/Vector_DB-Qdrant-critical.svg)](https://qdrant.tech/)

> This service was built by the RAG team at ATIN and is bundled here so the voice app can run against a real backend. The changes made since then are listed in [../docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md#changes-to-the-bundled-rag-service-chunking). No documents are included.

A RAG (Retrieval-Augmented Generation) pipeline for Vietnamese documents. It features a multi-stage ingestion process that extracts text, tables, and images, creating high-quality semantic chunks for complex retrieval tasks.

Detailed architecture and flow documentation:
- [System Architecture](docs/system-architecture.md) (Vietnamese)

## 🚀 Key Features

*   **Vietnamese Processing:** a local `sentence-transformers` embedding model (the demo uses a Vietnamese fine-tune of bge-m3) and `pyvi` word segmentation for keyword search.
*   **Multi-Modal Ingestion:** 
    *   **PDF/DOCX Extraction:** Sophisticated parsing that respects document hierarchy (headings, sections).
    *   **Table Extraction:** Converts tables to Markdown. For PDFs this needs `camelot-py`, which is commented out in `requirements.txt`; without it PDF tables stay in the text.
    *   **Image Understanding:** Extracts images from PDF and DOCX, then generates semantic descriptions with vLLM vision to enable visual RAG.
*   **Retrieval:** dense (semantic) search by default; `RETRIEVAL_MODE=hybrid` adds BM25 keyword search and merges both lists with Reciprocal Rank Fusion (RRF). An optional reranker has three modes (see [Configuration](#2-configuration)).
*   **Routing (LangGraph):** A state-machine workflow that routes queries between:
    *   **Text RAG:** For standard document-based questions.
    *   **Image RAG:** For questions requiring visual context (graphs, charts, photos).
    *   **General Knowledge:** For off-topic or general queries.
*   **Backend:** FastAPI with Pydantic validation, real token streaming (`/chat?stream=true`), SQLite metadata and Qdrant vectors. The JWT login routes are only an example with an in-memory user list: `/chat`, `/documents` and `/workspaces` are **not** protected.

---

## 🛠 Project Structure

```text
├── app/                       # Main application package
│   ├── api/                   # FastAPI endpoints (Routes, Schemas, Auth)
│   ├── bot/                   # LangGraph workflow, prompts, token streaming
│   ├── core/                  # Configuration, LLM client, providers, security
│   ├── domain/                # Internal types
│   ├── ingestion/             # Document parsers (PDF, scanned PDF, DOCX, TXT)
│   ├── repositories/          # SQLite metadata (workspaces, documents)
│   ├── retrieval/             # Builds the context text for the prompt
│   ├── services/              # document/, ml/, prompt/, retrieval/, vector/, workspace/
│   └── utils/                 # Text processing; older retrievers used by the eval scripts
├── scripts/                   # Ingestion and evaluation scripts
├── tests/                     # pytest
├── docs/system-architecture.md
├── data/                      # Created at runtime: uploads, SQLite, system prompts (not in Git)
├── models/                    # Local model weights (not in Git)
├── main.py                    # Root entry point for API Server
└── requirements.txt           # Project dependencies
```

---

## 📦 Installation

### Prerequisites
- Python 3.10 or higher
- Qdrant Vector Database (local or cloud)
- An OpenAI-compatible LLM endpoint (vLLM or Ollama)
- A local embedding model; a reranker is optional

### 1. Clone & Setup
```bash
git clone https://github.com/vutl/RAG-TTS.git
cd RAG-TTS/chunking
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configuration
Create a `.env` file in `chunking/`:
```env
QDRANT_URL=http://localhost:6333
VLLM_API_URL=http://your-llm-endpoint:8000/v1   # Ollama: http://localhost:11434/v1
VLLM_MODEL_NAME=Qwen/Qwen2.5-7B-Instruct
EMBEDDING_MODEL_PATH=models/vietnamese_embedding
RERANKER_MODEL_PATH=models/Vietnamese_Reranker
SECRET_KEY=your_jwt_secret
```

Retrieval and prompt settings (all in `app/core/config.py`). The code defaults keep the original behaviour; the last column is what the voice demo uses. The numbers in [../docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md) were measured with it too, without the last four rows (second try, small talk) unless a table says otherwise:

| Variable | Values | Default | Voice demo |
|---|---|---|---|
| `RETRIEVAL_MODE` | `dense`, `hybrid` (BM25 + dense, RRF) | `dense` | `hybrid` |
| `RERANKER_MODE` | `bi_encoder` (original), `cross_encoder` (how the checkpoint was trained), `none` | `bi_encoder` | `none` |
| `ROUTER_MODE` | `llm` (one extra LLM call), `rules` | `llm` | `rules` |
| `TEXT_TOP_K` | chunks in the prompt | `5` | `3` |
| `QUERY_REWRITE_MIN_WORDS` | rewrite questions with at least N words, `0` = off | `0` | `25` |
| `REFUSAL_RETRY_PROMPT_ID` | system prompt for one second try when the answer is `REFUSAL_TEXT`; empty = off | empty | a less strict voice prompt |
| `REFUSAL_RETRY_TOP_K`, `REFUSAL_RETRY_MAX_CHARS` | chunks and characters in the second prompt | `8`, `12000` | same |
| `REFUSAL_TEXT` | start of the refusal sentence. The first system prompt must tell the model to refuse with exactly this sentence, otherwise there is never a second try | `Xin lỗi, tài liệu hiện có không có thông tin này` | same |
| `SMALL_TALK_PROMPT_ID` | system prompt for greetings; empty = the request's own prompt | empty | a short greeting prompt |

With the `Vietnamese_Reranker` checkpoint, do not use the default `bi_encoder`: it drops the checkpoint's scoring head and pushed the right chunk out of the top 5 in 113 of 154 test questions.

### 3. Start the Server
```bash
python main.py
```
The API will be available at `http://localhost:1459`. You can access the interactive Swagger documentation at `/docs`.

---

## 💡 Quick Start

### Ingesting a Document via CLI
For bulk processing or testing without the API:
```bash
python scripts/ingest.py --input my_document.pdf --workspace-name my-workspace
```

### Asking a Question via API
```bash
curl -X 'POST' \
  'http://localhost:1459/chat' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "question": "Những rủi ro chính trong báo cáo này là gì?",
  "workspace_id": "<workspace id from GET /workspaces>",
  "system_prompt_id": "rag_answer"
}'
```

Add `?stream=true` to receive the answer token by token as server-sent events.

---

## 🔍 Detailed Component Breakdown

### Ingestion Pipeline
1.  **Preprocessing:** Cleans text, detects headers/footers, and normalizes font sizes.
2.  **Structural Analysis:** Identifies headings to create logical section boundaries rather than arbitrary character splits.
3.  **Extraction:**
    *   **Tables:** Uses specialized tools to convert visual tables to structured Markdown.
    *   **Images:** Saves images locally and uses a Vision model to generate a text "summary" that is indexed alongside text.
4.  **Indexing:** Vectorizes chunks and stores them in Qdrant per workspace collection with detailed metadata (document, page, source, type).

### Retrieval Strategy
`app/services/retrieval/retriever_service.py`, for text questions:
1.  **Dense search:** the embedding model finds the 15 most similar chunks in Qdrant.
2.  **Keyword search** (`RETRIEVAL_MODE=hybrid` only): BM25 (`lexical_index.py`) finds 15 chunks by exact words.
3.  **Fusion** (hybrid only): RRF with k = 60 merges the two lists by rank.
4.  **Rerank:** reorders the candidates according to `RERANKER_MODE`, or keeps their order (`none`, or if the reranker fails).
5.  The first `TEXT_TOP_K` chunks go into the prompt.

---

## 📊 Development & Evaluation
```bash
python -m pytest -q
```

Evaluation scripts in `scripts/`. They read test sets from `data/`, which are not included; the paths are set inside the scripts:
- `evaluate_retrieval.py`: retrieval against ground truth.
- `eval_rerank.py`: compares retrievers and rerankers.

---

## 📝 License
The original README named the MIT License, but no LICENSE file is present in this copy.

## 👥 Authors & Acknowledgments
- Built by the AI Engineering Team at ATIN.
- Special thanks to the developers of LangChain, LangGraph, and Qdrant.
- Vietnamese NLP powered by pyvi and community models.
