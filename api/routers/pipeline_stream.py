from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from rag_tts_app.api.dependencies import get_app_settings, get_rag_tts_service
from rag_tts_app.core.settings import Settings
from rag_tts_app.services.rag_tts_service import RagTtsService
from rag_tts_app.services.streaming_pipeline_common import sse
from rag_tts_app.services.streaming_pipeline_custom import start_streaming_pipeline
from rag_tts_app.services.streaming_pipeline_models import StreamContext
from rag_tts_app.services.streaming_pipeline_pipecat import start_pipecat_streaming_pipeline


router = APIRouter(prefix="/pipeline", tags=["pipeline"])


SUPPORTED_AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".m4a", ".ogg", ".webm", ".weba", ".mp4")
CONTENT_TYPE_SUFFIXES = {
    "audio/wav": ".wav",
    "audio/wave": ".wav",
    "audio/x-wav": ".wav",
    "audio/flac": ".flac",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/mp4": ".mp4",
    "audio/aac": ".m4a",
    "audio/ogg": ".ogg",
    "audio/webm": ".webm",
    "video/webm": ".webm",
}


@router.post("/stt-rag-tts/stream")
async def stt_rag_tts_stream(
    audio: UploadFile = File(...),
    workspace_id: str | None = Form(default=None),
    document_ids: str | None = Form(default=None),
    system_prompt_id: str | None = Form(default=None),
    history: str | None = Form(default=None),
    voice_id: str | None = Form(default=None),
    max_chars: int = Form(default=256),
    temperature: float = Form(default=0.7),
    timeout: int = Form(default=180),
    tts_workers: int | None = Form(default=None),
    service: RagTtsService = Depends(get_rag_tts_service),
    settings: Settings = Depends(get_app_settings),
) -> StreamingResponse:
    filename = (audio.filename or "audio.wav").lower()
    suffix = _resolve_audio_suffix(filename, audio.content_type)
    if suffix is None:
        raise HTTPException(status_code=400, detail="Unsupported audio type")

    payload = audio.file.read()

    try:
        import time

        asr_t0 = time.perf_counter()
        transcript = service.transcribe_audio(payload, suffix=suffix)
        asr_elapsed = time.perf_counter() - asr_t0
        transcript_path = _write_transcript_file(transcript, settings)
    except Exception as exc:
        async def error_stream():
            yield sse("error", {"stage": "asr", "message": str(exc)})

        return StreamingResponse(error_stream(), media_type="text/event-stream")

    async def start_stream():
        yield sse(
            "asr_done",
            {
                "transcript": transcript,
                "transcript_path": transcript_path,
                "timings": {"asr": asr_elapsed},
            },
        )
        resolved_workspace_id = (workspace_id or settings.workspace_id).strip()
        resolved_system_prompt_id = (system_prompt_id or settings.system_prompt_id).strip()
        if not resolved_workspace_id:
            yield sse("error", {"stage": "rag", "message": "workspace_id is required"})
            return

        inner = start_streaming_pipeline(
            service=service,
            settings=settings,
            context=StreamContext(
                question=transcript,
                workspace_id=resolved_workspace_id,
                document_ids=_parse_document_ids(document_ids),
                system_prompt_id=resolved_system_prompt_id,
                history=_parse_history(history),
                voice_id=voice_id,
                max_chars=max_chars,
                temperature=temperature,
                timeout=timeout,
                tts_workers=_resolve_tts_workers(tts_workers, settings),
            ),
        )
        async for chunk in inner.body_iterator:
            yield chunk

    return StreamingResponse(start_stream(), media_type="text/event-stream")


@router.post("/rag-tts/stream")
def rag_tts_stream(
    question: str = Form(...),
    workspace_id: str | None = Form(default=None),
    document_ids: str | None = Form(default=None),
    system_prompt_id: str | None = Form(default=None),
    history: str | None = Form(default=None),
    voice_id: str | None = Form(default=None),
    max_chars: int = Form(default=256),
    temperature: float = Form(default=0.7),
    timeout: int = Form(default=180),
    tts_workers: int | None = Form(default=None),
    service: RagTtsService = Depends(get_rag_tts_service),
    settings: Settings = Depends(get_app_settings),
) -> StreamingResponse:
    resolved_workspace_id = (workspace_id or settings.workspace_id).strip()
    resolved_system_prompt_id = (system_prompt_id or settings.system_prompt_id).strip()
    if not resolved_workspace_id:
        def error_stream():
            yield sse("error", {"stage": "rag", "message": "workspace_id is required"})

        return StreamingResponse(error_stream(), media_type="text/event-stream")

    return start_streaming_pipeline(
        service=service,
        settings=settings,
        context=StreamContext(
            question=question.strip(),
            workspace_id=resolved_workspace_id,
            document_ids=_parse_document_ids(document_ids),
            system_prompt_id=resolved_system_prompt_id,
            history=_parse_history(history),
            voice_id=voice_id,
            max_chars=max_chars,
            temperature=temperature,
            timeout=timeout,
            tts_workers=_resolve_tts_workers(tts_workers, settings),
        ),
    )


@router.post("/rag-tts/pipecat-stream")
def rag_tts_pipecat_stream(
    question: str = Form(...),
    workspace_id: str | None = Form(default=None),
    document_ids: str | None = Form(default=None),
    system_prompt_id: str | None = Form(default=None),
    history: str | None = Form(default=None),
    voice_id: str | None = Form(default=None),
    max_chars: int = Form(default=256),
    temperature: float = Form(default=0.7),
    timeout: int = Form(default=180),
    tts_workers: int | None = Form(default=None),
    service: RagTtsService = Depends(get_rag_tts_service),
    settings: Settings = Depends(get_app_settings),
) -> StreamingResponse:
    resolved_workspace_id = (workspace_id or settings.workspace_id).strip()
    resolved_system_prompt_id = (system_prompt_id or settings.system_prompt_id).strip()
    if not resolved_workspace_id:
        def error_stream():
            yield sse("error", {"stage": "rag", "message": "workspace_id is required"})

        return StreamingResponse(error_stream(), media_type="text/event-stream")

    try:
        return start_pipecat_streaming_pipeline(
            service=service,
            settings=settings,
            context=StreamContext(
                question=question.strip(),
                workspace_id=resolved_workspace_id,
                document_ids=_parse_document_ids(document_ids),
                system_prompt_id=resolved_system_prompt_id,
                history=_parse_history(history),
                voice_id=voice_id,
                max_chars=max_chars,
                temperature=temperature,
                timeout=timeout,
                tts_workers=_resolve_tts_workers(tts_workers, settings),
            ),
        )
    except ModuleNotFoundError as exc:
        def error_stream():
            yield sse("error", {"stage": "pipecat", "message": f"Pipecat import failed: {exc}"})

        return StreamingResponse(error_stream(), media_type="text/event-stream")


def _parse_document_ids(raw: str | None) -> list[str]:
    return _parse_string_list(raw)


def _resolve_tts_workers(raw: int | None, settings: Settings) -> int:
    value = raw if raw is not None else settings.tts_workers
    return max(1, min(int(value or 1), 4))


def _resolve_audio_suffix(filename: str, content_type: str | None) -> str | None:
    file_suffix = Path(filename).suffix.lower()
    media_type = (content_type or "").split(";", 1)[0].strip().lower()
    content_suffix = CONTENT_TYPE_SUFFIXES.get(media_type)

    if content_suffix in SUPPORTED_AUDIO_SUFFIXES and content_suffix != ".wav":
        return content_suffix
    if file_suffix in SUPPORTED_AUDIO_SUFFIXES:
        return file_suffix
    if content_suffix in SUPPORTED_AUDIO_SUFFIXES:
        return content_suffix
    return None


def _parse_history(raw: str | None) -> list[list[str]]:
    if not raw or not raw.strip():
        return []
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, list):
        return []

    history: list[list[str]] = []
    for item in payload:
        if not isinstance(item, list) or len(item) < 2:
            continue
        user_text = str(item[0] or "").strip()
        assistant_text = str(item[1] or "").strip()
        if user_text or assistant_text:
            history.append([user_text, assistant_text])
    return history


def _parse_string_list(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return []
    text = raw.strip()
    try:
        payload = json.loads(text)
        if isinstance(payload, list):
            return _unique_strings(payload)
    except json.JSONDecodeError:
        pass
    return _unique_strings(text.split(","))


def _unique_strings(values: list[Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        if text and text not in seen:
            out.append(text)
            seen.add(text)
    return out


def _write_transcript_file(transcript: str, settings: Settings) -> str:
    transcript_dir = Path(settings.output_dir) / "transcripts"
    transcript_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    transcript_path = transcript_dir / f"asr_{ts}.txt"
    transcript_path.write_text(transcript + "\n", encoding="utf-8")
    return str(transcript_path)
