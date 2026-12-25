from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
import time
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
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
    request_t0 = time.perf_counter()
    filename = (audio.filename or "audio.wav").lower()
    suffix = _resolve_audio_suffix(filename, audio.content_type)
    if suffix is None:
        raise HTTPException(status_code=400, detail="Unsupported audio type")

    payload = await audio.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Empty audio file")

    try:
        asr_t0 = time.perf_counter()
        # ASR is CPU-bound and synchronous. Calling it directly inside this
        # `async def` would block the event loop, so every other request
        # (including in-flight SSE streams) would stall until it finished.
        transcript, asr_stats = await run_in_threadpool(service.transcribe_audio_with_stats, payload, suffix=suffix)
        asr_elapsed = time.perf_counter() - asr_t0
        transcript_path = await run_in_threadpool(_write_transcript_file, transcript, settings)
    except Exception as exc:
        # Bind the message now: Python deletes `exc` when the except block ends,
        # and the generator below only runs after this function has returned.
        message = str(exc)

        async def error_stream():
            yield sse("error", {"stage": "asr", "message": message})

        return StreamingResponse(error_stream(), media_type="text/event-stream")

    async def start_stream():
        yield sse(
            "asr_done",
            {
                "transcript": transcript,
                "transcript_path": transcript_path,
                "timings": {
                    "asr": asr_elapsed,
                    "asr_ms": asr_elapsed * 1000.0,
                    "asr_audio_s": asr_stats["audio_s"],
                    "asr_decode_ms": asr_stats["decode_s"] * 1000.0,
                    "asr_rtf": asr_stats["rtf"],
                    "e2e_asr_done_ms": (time.perf_counter() - request_t0) * 1000.0,
                },
            },
        )
        if not transcript.strip():
            # Silence, noise or music: without this the empty question went to the LLM
            # and the user heard "the documents have no information on this".
            yield sse("error", {"stage": "asr", "message": "No speech recognized in the audio"})
            return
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
                request_t0=request_t0,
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
        message = f"Pipecat import failed: {exc}"

        def error_stream():
            yield sse("error", {"stage": "pipecat", "message": message})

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
