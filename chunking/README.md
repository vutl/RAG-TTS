# Vietnamese Document RAG & Ingestion Pipeline

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109.0+-009688.svg)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_Workflow-red.svg)](https://github.com/langchain-ai/langgraph)
[![Qdrant](https://img.shields.io/badge/Vector_DB-Qdrant-critical.svg)](https://qdrant.tech/)

A production-ready RAG (Retrieval-Augmented Generation) pipeline specifically optimized for Vietnamese documents. It features a multi-stage ingestion process that extracts text, tables, and images, creating high-quality semantic chunks for complex retrieval tasks.

Detailed architecture and flow documentation:
- [System Architecture](docs/system-architecture.md)

## 🚀 Key Features

*   **Advanced Vietnamese Processing:** Optimized for the Vietnamese language using PhoBERT-based embeddings and specialized tokenizers.
*   **Multi-Modal Ingestion:** 
    *   **PDF/DOCX Extraction:** Sophisticated parsing that respects document hierarchy (headings, sections).
    *   **Table Extraction:** Automatically identifies tables and converts them to Markdown format for better LLM reasoning.
    *   **Image Understanding:** Extracts images from PDF and DOCX, then generates semantic descriptions with vLLM vision to enable visual RAG.
*   **Hybrid Retrieval System:** Combines BM25 (keyword) and Dense (semantic) search using Reciprocal Rank Fusion (RRF) and Cross-Encoder reranking for maximum precision.
*   **Agentic Reasoning (LangGraph):** A robust state-machine workflow that routes queries between:
    *   **Text RAG:** For standard document-based questions.
    *   **Image RAG:** For questions requiring visual context (graphs, charts, photos).
    *   **General Knowledge:** For off-topic or general queries.
*   **Production-Ready Backend:** Built with FastAPI, featuring JWT authentication, Pydantic validation, and scalable vector search.

---

## 🛠 Project Structure

```text
├── app/                       # Main application package
│   ├── api/                   # FastAPI endpoints (Routes, Schemas, Auth)
│   ├── bot/                   # RAG reasoning logic (LangGraph workflow)
│   ├── ingestion/             # Document processing pipelines (PDF, DOCX)
│   ├── core/                  # Configuration, LLM setup, Security
│   └── utils/                 # Hybrid retrieval (BM25, RRF), Text processing
├── scripts/                   # Evaluation, Reranking, and Embedding scripts
├── data/                      # Sample documents and test files
├── models/                    # Local model weights (Embeddings, Reranker)
├── main.py                    # Root entry point for API Server
└── requirements.txt           # Project dependencies
```

---

## 📦 Installation

### Prerequisites
- Python 3.10 or higher
- Qdrant Vector Database (local or cloud)

### 1. Clone & Setup
```bash
git clone <repository-url>
cd chunking
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configuration
Create a `.env` file in the root directory:
```env
QDRANT_URL=http://localhost:6333
VLLM_API_URL=http://your-vllm-endpoint:8000/v1
VLLM_MODEL_NAME=Qwen/Qwen2.5-7B-Instruct
EMBEDDING_MODEL_PATH=models/vietnamese_embedding
RERANKER_MODEL_PATH=models/Vietnamese_Reranker
SECRET_KEY=your_jwt_secret
```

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
python -m app.ingestion.pipeline --input data/danh_gia.pdf --output out.json
```

### Asking a Question via API
```bash
curl -X 'POST' \
  'http://localhost:1459/api/chat' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "message": "Những rủi ro chính trong báo cáo này là gì?",
  "collection_name": "danh_gia"
}'
```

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
Our `hybrid_retrieval.py` implements a sophisticated multi-stage search:
1.  **Sparse Search:** BM25 retrieves candidates based on exact keyword matches.
2.  **Dense Search:** Bi-encoders find semantically similar content.
3.  **Fusion:** RRF combines both lists to provide a balanced candidate set.
4.  **Rerank:** A Cross-Encoder (Reranker) scores candidates against the query for the final top-K selection.

---

## 📊 Development & Evaluation
Use the scripts in `/scripts` to evaluate your retrieval performance:
- `evaluate_retrieval.py`: Runs automated tests against ground truth.
- `eval_rerank.py`: Compares different reranker models.

---

## 📝 License
This project is licensed under the MIT License - see the LICENSE file for details.

## 👥 Authors & Acknowledgments
- Maintained by the AI Engineering Team.
- Special thanks to the developers of LangChain, LangGraph, and Qdrant.
- Vietnamese NLP powered by PhoBERT and community models.
