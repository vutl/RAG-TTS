from __future__ import annotations

from rag_tts_app.core.settings import get_settings
from rag_tts_app.services.rag_tts_service import RagTtsService
from rag_tts_app.services.streaming_asr.engine import StreamingAsrEngine


_settings = get_settings()
_service = RagTtsService(_settings)
_streaming_asr: StreamingAsrEngine | None = None


def get_rag_tts_service() -> RagTtsService:
    return _service


def get_app_settings():
    return _settings


def get_streaming_asr_engine() -> StreamingAsrEngine:
    global _streaming_asr
    if _streaming_asr is None:
        _streaming_asr = StreamingAsrEngine(_settings, _service.get_asr())
    return _streaming_asr
