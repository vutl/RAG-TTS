import json
import logging
import traceback

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.api.dependencies import get_chat_service
from app.api.schemas import ChatRequest, ChatResponse
from app.services.retrieval.chat_service import ChatService

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def handle_chat(
    request: ChatRequest,
    stream: bool = False,
    chat_service: ChatService = Depends(get_chat_service),
):
    if isinstance(request.collections, str):
        collections = [request.collections] if request.collections.strip() else []
    else:
        collections = [c for c in (request.collections or []) if c and c.strip()]

    if not request.workspace_id and not request.document_ids and not collections:
        raise HTTPException(
            status_code=400,
            detail=(
                "Vui lòng cung cấp `workspace_id` hoặc `document_ids` "
                "để truy vấn."
            ),
        )

    prompt_id = request.system_prompt_id or "rag_answer"

    try:
        if stream:
            # Validate first (404/400 still possible), then stream real LLM tokens.
            prepared = chat_service.prepare_chat(
                question=request.question,
                system_prompt_id=prompt_id,
                history=request.history,
                workspace_id=request.workspace_id,
                document_ids=request.document_ids,
                collections=collections,
            )

            async def event_generator():
                try:
                    async for kind, value in chat_service.stream_prepared_chat(prepared):
                        if kind == "delta":
                            yield f"data: {json.dumps({'delta': value})}\n\n"
                        else:
                            final_payload = {
                                "done": True,
                                "images": value.images,
                                "source_collections": value.source_collections,
                                "source_documents": value.source_document_ids,
                                "workspace_id": value.workspace_id,
                            }
                            yield f"data: {json.dumps(final_payload)}\n\n"
                except Exception as exc:  # headers are sent: report in-band, then end the stream
                    logger.error("Lỗi khi stream câu trả lời: %s", exc)
                    traceback.print_exc()
                    yield f"data: {json.dumps({'error': 'Đã xảy ra lỗi nội bộ trong server.', 'done': True})}\n\n"

            return StreamingResponse(event_generator(), media_type="text/event-stream")

        chat_result = await chat_service.chat(
            question=request.question,
            system_prompt_id=prompt_id,
            history=request.history,
            workspace_id=request.workspace_id,
            document_ids=request.document_ids,
            collections=collections,
        )

        return ChatResponse(
            answer=chat_result.answer,
            images=chat_result.images,
            source_collections=chat_result.source_collections,
            source_documents=chat_result.source_document_ids,
            workspace_id=chat_result.workspace_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Đã xảy ra lỗi nghiêm trọng trong quá trình xử lý: %s", exc)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Đã xảy ra lỗi nội bộ trong server.")
