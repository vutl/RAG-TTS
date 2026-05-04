from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    app_name: str = "RAG TTS API"
    api_prefix: str = "/api"
    host: str = "127.0.0.1"
    port: int = 8061
    rag_url: str = "http://192.168.1.198:1459/chat"
    workspace_id: str = "ws_779e3e04"
    system_prompt_id: str = "t2s"
    output_dir: Path = Path("outputs")
    tts_mode: str = "auto"
    tts_device: str = "auto"
    default_voice_id: str = ""
    asr_model: str = "zipformer"
    asr_repo_id: str = "hynt/Zipformer-30M-RNNT-6000h"
    asr_weights_dir: Path = Path("rag_tts_app/resources/weights/zipformer")
    asr_num_threads: int = 4
    preload_asr: bool = True
    stream_segment_max_chars: int = 160
    stream_segment_min_chars: int = 20
    stream_segment_idle_ms: int = 700
    rag_stream_read_timeout: int = 40
    tts_workers: int = 1


def get_settings() -> Settings:
    return Settings(
        app_name=os.getenv("RAG_TTS_APP_NAME", "RAG TTS API"),
        api_prefix=os.getenv("RAG_TTS_API_PREFIX", "/api"),
        host=os.getenv("RAG_TTS_HOST", "127.0.0.1"),
        port=int(os.getenv("RAG_TTS_PORT", "8061")),
        rag_url=os.getenv("RAG_CHAT_URL", "http://192.168.1.198:1459/chat"),
        workspace_id=os.getenv("RAG_WORKSPACE_ID", "ws_779e3e04"),
        system_prompt_id=os.getenv("RAG_SYSTEM_PROMPT_ID", "t2s"),
        output_dir=Path(os.getenv("RAG_TTS_OUTPUT_DIR", "outputs")),
        tts_mode=os.getenv("RAG_TTS_MODE", "auto"),
        tts_device=os.getenv("RAG_TTS_DEVICE", "auto"),
        default_voice_id=os.getenv("RAG_TTS_DEFAULT_VOICE_ID", ""),
        asr_model=os.getenv("RAG_TTS_ASR_MODEL", "zipformer"),
        asr_repo_id=os.getenv("RAG_TTS_ASR_REPO_ID", "hynt/Zipformer-30M-RNNT-6000h"),
        asr_weights_dir=Path(os.getenv("RAG_TTS_ASR_WEIGHTS_DIR", "rag_tts_app/resources/weights/zipformer")),
        asr_num_threads=int(os.getenv("RAG_TTS_ASR_NUM_THREADS", "4")),
        preload_asr=os.getenv("RAG_TTS_PRELOAD_ASR", "1").strip().lower() in {"1", "true", "yes", "on"},
        stream_segment_max_chars=int(os.getenv("RAG_TTS_SEGMENT_MAX_CHARS", "160")),
        stream_segment_min_chars=int(os.getenv("RAG_TTS_SEGMENT_MIN_CHARS", "20")),
        stream_segment_idle_ms=int(os.getenv("RAG_TTS_SEGMENT_IDLE_MS", "700")),
        rag_stream_read_timeout=int(os.getenv("RAG_TTS_RAG_READ_TIMEOUT", "40")),
        tts_workers=int(os.getenv("RAG_TTS_WORKERS", "1")),
    )
