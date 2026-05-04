from __future__ import annotations

from datetime import datetime
from pathlib import Path
import time

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from rag_tts_app.api.dependencies import get_app_settings, get_rag_tts_service
from rag_tts_app.schemas.rag_tts import AsrTranscribeResponse
from rag_tts_app.services.rag_tts_service import RagTtsService


router = APIRouter(prefix="/asr", tags=["asr"])


@router.post("/transcribe", response_model=AsrTranscribeResponse)
def transcribe(
    audio: UploadFile = File(...),
    service: RagTtsService = Depends(get_rag_tts_service),
) -> AsrTranscribeResponse:
    filename = (audio.filename or "audio.wav").lower()
    if not filename.endswith((".wav", ".flac", ".mp3", ".m4a", ".ogg")):
        raise HTTPException(status_code=400, detail="Unsupported audio type")

    try:
        payload = audio.file.read()
        suffix = "." + filename.split(".")[-1] if "." in filename else ".wav"
        asr_t0 = time.perf_counter()
        transcript = service.transcribe_audio(payload, suffix=suffix)
        settings = get_app_settings()
        transcript_dir = Path(settings.output_dir) / "transcripts"
        transcript_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        transcript_path = transcript_dir / f"asr_{ts}.txt"
        transcript_path.write_text(transcript + "\n", encoding="utf-8")
        return AsrTranscribeResponse(
            transcript=transcript,
            transcript_path=str(transcript_path),
            timings={"asr": time.perf_counter() - asr_t0},
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"ASR transcription failed: {exc}") from exc
