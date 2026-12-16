from __future__ import annotations

import requests
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from rag_tts_app.api.dependencies import get_rag_tts_service
from rag_tts_app.schemas.rag_tts import HealthResponse, SttRagTtsResponse, SynthesizeRequest, SynthesizeResponse
from rag_tts_app.services.rag_tts_service import RagTtsService


router = APIRouter(prefix="/rag-tts", tags=["rag-tts"])


@router.get("/health", response_model=HealthResponse)
def health(service: RagTtsService = Depends(get_rag_tts_service)) -> HealthResponse:
    try:
        payload = service.health()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Service init failed: {exc}") from exc
    return HealthResponse(**payload)


@router.post("/synthesize", response_model=SynthesizeResponse)
def synthesize(
    req: SynthesizeRequest,
    service: RagTtsService = Depends(get_rag_tts_service),
) -> SynthesizeResponse:
    try:
        return service.synthesize(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"RAG request failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"TTS synthesis failed: {exc}") from exc


@router.post("/stt-synthesize", response_model=SttRagTtsResponse)
def stt_synthesize(
    audio: UploadFile = File(...),
    workspace_id: str | None = Form(default=None),
    system_prompt_id: str | None = Form(default=None),
    voice_id: str | None = Form(default=None),
    max_chars: int = Form(default=256),
    temperature: float = Form(default=0.7),
    max_answer_chars: int = Form(default=0),
    timeout: int = Form(default=180),
    service: RagTtsService = Depends(get_rag_tts_service),
) -> SttRagTtsResponse:
    filename = (audio.filename or "audio.wav").lower()
    if not filename.endswith((".wav", ".flac", ".mp3", ".m4a", ".ogg")):
        raise HTTPException(status_code=400, detail="Unsupported audio type")

    try:
        payload = audio.file.read()
        suffix = "." + filename.split(".")[-1] if "." in filename else ".wav"
        return service.stt_rag_tts(
            audio_bytes=payload,
            audio_suffix=suffix,
            workspace_id=workspace_id,
            system_prompt_id=system_prompt_id,
            voice_id=voice_id,
            max_chars=max_chars,
            temperature=temperature,
            max_answer_chars=max_answer_chars,
            timeout=timeout,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"RAG request failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"STT-RAG-TTS failed: {exc}") from exc
