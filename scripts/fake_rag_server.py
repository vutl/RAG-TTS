"""A stand-in RAG service that speaks the same HTTP contract as the real one.

Use it to run the whole voice loop (ASR -> "RAG" -> TTS -> browser) on a machine
that has no access to the real RAG service. It does not retrieve anything: it
streams a fixed Vietnamese answer that repeats the question, token by token,
at roughly LLM speed.

    python scripts/fake_rag_server.py --port 1459
    RAG_CHAT_URL=http://127.0.0.1:1459/chat ./scripts/run.sh

Contract (what RAG-TTS needs from any RAG backend):

    POST /chat?stream=true   JSON {question, history, workspace_id | document_ids, system_prompt_id?}
        -> text/event-stream, one line per token:  data: {"delta": "..."}
           ends with:                               data: [DONE]   (or data: {"done": true})
    POST /chat               same body -> JSON {"answer": "...", "source_documents": [...], "workspace_id": "..."}
    GET  /workspaces         -> JSON [{"workspace_id": "...", "name": "..."}]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

ANSWER = (
    "Bạn vừa hỏi: {question}. "
    "Đây là câu trả lời thử nghiệm từ máy chủ RAG giả, dùng để kiểm tra luồng nhận dạng giọng nói, "
    "tổng hợp giọng nói và phát âm thanh. "
    "Khi kết nối với dịch vụ RAG thật, câu trả lời sẽ được lấy từ tài liệu nội bộ."
)

app = FastAPI(title="fake RAG service")
TOKEN_DELAY_S = 0.03


def _answer(body: dict) -> str:
    question = str(body.get("question") or "").strip().rstrip("?.!") or "không có câu hỏi"
    return ANSWER.format(question=question)


@app.get("/workspaces")
def workspaces() -> list[dict]:
    return [{"workspace_id": "default", "name": "Fake RAG (no documents)"}]


@app.post("/chat")
async def chat(request: Request):
    body = await request.json()
    if not body.get("workspace_id") and not body.get("document_ids"):
        return JSONResponse({"detail": "workspace_id or document_ids is required"}, status_code=422)
    answer = _answer(body)

    if request.query_params.get("stream", "").lower() != "true":
        return {"answer": answer, "source_documents": [], "workspace_id": body.get("workspace_id")}

    async def events():
        # Split into word + following space, like LLM tokens.
        for tok in re.findall(r"\S+\s*", answer):
            yield f"data: {json.dumps({'delta': tok}, ensure_ascii=False)}\n\n"
            await asyncio.sleep(TOKEN_DELAY_S)
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=1459)
    ap.add_argument("--token-delay", type=float, default=TOKEN_DELAY_S, help="seconds between tokens")
    args = ap.parse_args()
    TOKEN_DELAY_S = args.token_delay
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
