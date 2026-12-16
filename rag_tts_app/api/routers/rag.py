from __future__ import annotations

import requests
from fastapi import APIRouter, Depends, HTTPException
from urllib.parse import urlsplit, urlunsplit

from rag_tts_app.api.dependencies import get_app_settings, get_rag_tts_service
from rag_tts_app.schemas.rag_tts import RagAskRequest, RagAskResponse
from rag_tts_app.core.settings import Settings
from rag_tts_app.services.rag_tts_service import RagTtsService


router = APIRouter(prefix="/rag", tags=["rag"])


def _rag_base_url(settings: Settings) -> str:
    parsed = urlsplit(settings.rag_url)
    return urlunsplit((parsed.scheme, parsed.netloc, "", "", "")).rstrip("/")


@router.get("/workspaces")
def list_workspaces(settings: Settings = Depends(get_app_settings)) -> list[dict]:
    try:
        base = _rag_base_url(settings)
        resp = requests.get(f"{base}/workspaces", timeout=20)
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, list):
            return payload
        raise HTTPException(status_code=502, detail="Unexpected workspace payload from RAG server")
    except requests.HTTPError as exc:
        detail = exc.response.text if exc.response is not None else str(exc)
        raise HTTPException(status_code=502, detail=f"RAG workspace list failed: {detail[:400]}") from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"RAG workspace list failed: {exc}") from exc


@router.post("/ask", response_model=RagAskResponse)
def ask(
    req: RagAskRequest,
    service: RagTtsService = Depends(get_rag_tts_service),
) -> RagAskResponse:
    try:
        rag_result = service.ask_rag_with_metadata(
            question=req.question,
            workspace_id=req.workspace_id,
            document_ids=req.document_ids,
            system_prompt_id=req.system_prompt_id,
            history=req.history,
            timeout=req.timeout,
        )
        if not rag_result.answer:
            raise ValueError("Empty answer from RAG")
        return RagAskResponse(
            answer=rag_result.answer,
            timings={"rag": rag_result.elapsed},
            source_documents=rag_result.source_documents,
            workspace_id=rag_result.workspace_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"RAG request failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG ask failed: {exc}") from exc
