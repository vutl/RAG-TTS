from __future__ import annotations

from rag_tts_app.core.settings import get_settings
from rag_tts_app.services.rag_tts_service import RagTtsService


_settings = get_settings()
_service = RagTtsService(_settings)


def get_rag_tts_service() -> RagTtsService:
    return _service


def get_app_settings():
    return _settings
