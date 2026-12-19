from __future__ import annotations

import requests
from fastapi import APIRouter, Depends, HTTPException

from rag_tts_app.api.dependencies import get_rag_tts_service
from rag_tts_app.schemas.rag_tts import SynthesizeRequest, SynthesizeResponse
from rag_tts_app.services.rag_tts_service import RagTtsService


router = APIRouter(prefix="/tts", tags=["tts"])


@router.get("/voices")
def list_voices(service: RagTtsService = Depends(get_rag_tts_service)) -> dict:
    """Preset voices for the UI's voice dropdown: {"default": id, "voices": [{"id", "label"}]}."""
    try:
        return service.list_voices()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not list voices: {exc}") from exc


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
