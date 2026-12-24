from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# rag_tts_app/ and repository root (parent of the package).
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_REPO_ROOT = _PACKAGE_ROOT.parent

_DEFAULT_ASR_WEIGHTS_DIR = _PACKAGE_ROOT / "resources" / "weights" / "zipformer"
_DEFAULT_OUTPUT_DIR = _REPO_ROOT / "outputs"


def _resolve_path(value: str | Path, *, base: Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (base / path).resolve()


@dataclass(frozen=True)
class Settings:
    app_name: str = "RAG TTS API"
    api_prefix: str = "/api"
    host: str = "127.0.0.1"
    port: int = 8061
    rag_url: str = "http://127.0.0.1:1459/chat"
    workspace_id: str = "default"
    system_prompt_id: str = "rag_answer"
    output_dir: Path = _DEFAULT_OUTPUT_DIR
    tts_mode: str = "auto"
    tts_device: str = "auto"
    default_voice_id: str = ""
    asr_model: str = "zipformer"
    asr_repo_id: str = "hynt/Zipformer-30M-RNNT-6000h"
    asr_weights_dir: Path = _DEFAULT_ASR_WEIGHTS_DIR
    # 1, not 4: after each decode ONNX Runtime's worker threads spin-wait for ~1 s (2.5 cores busy
    # after a 41 ms decode). That spin lands exactly when the RAG service embeds the question on
    # CPU and slowed it 0.15 s -> 0.9 s. One thread: decode 41 -> 62 ms, no spin.
    asr_num_threads: int = 1
    asr_hotwords_file: Path | None = None            # domain terms -> beam search + biasing
    asr_hotwords_score: float = 2.0
    asr_max_active_paths: int = 32
    tts_pronunciation_file: Path | None = None       # "ACME = ác mi" lines, see speech_text
    preload_asr: bool = True
    preload_tts: bool = True                         # 0: start without VieNeu (ASR-only machines); TTS loads on first use
    stream_segment_max_chars: int = 160
    stream_segment_min_chars: int = 20
    stream_segment_idle_ms: int = 700
    stream_first_segment_min_chars: int = 12
    stream_first_segment_max_chars: int = 80
    # Send each segment's audio in short pieces as VieNeu generates them (infer_stream) instead of
    # after the whole segment (infer). On CPU: first audio of a segment 0.15 s instead of 1.3-1.4 s.
    tts_stream_pieces: bool = True
    rag_stream_read_timeout: int = 40
    tts_workers: int = 1
    # --- streaming ASR (WebSocket) ---
    streaming_asr_backend: str = "vad_offline"      # "vad_offline" | "online"
    vad_model_path: Path = _PACKAGE_ROOT / "resources" / "weights" / "vad" / "silero_vad.onnx"
    vad_threshold: float = 0.5
    vad_min_silence_s: float = 0.5                  # end-of-utterance hangover
    vad_min_speech_s: float = 0.25
    vad_max_speech_s: float = 20.0
    streaming_partial_interval_s: float = 0.6
    streaming_partial_max_window_s: float = 10.0
    online_asr_dir: Path = _PACKAGE_ROOT / "resources" / "weights" / "streaming_zipformer"
    online_decoding_method: str = "greedy_search"   # or "modified_beam_search" (needed for hotwords)
    online_rule1_s: float = 2.4
    online_rule2_s: float = 0.8
    online_rule3_s: float = 20.0
    online_hotwords_file: str = ""
    preload_streaming_asr: bool = False


def get_settings() -> Settings:
    output_dir = _resolve_path(
        os.getenv("RAG_TTS_OUTPUT_DIR", str(_DEFAULT_OUTPUT_DIR)),
        base=_REPO_ROOT,
    )
    asr_weights_dir = _resolve_path(
        os.getenv("RAG_TTS_ASR_WEIGHTS_DIR", str(_DEFAULT_ASR_WEIGHTS_DIR)),
        base=_REPO_ROOT,
    )

    return Settings(
        app_name=os.getenv("RAG_TTS_APP_NAME", "RAG TTS API"),
        api_prefix=os.getenv("RAG_TTS_API_PREFIX", "/api"),
        host=os.getenv("RAG_TTS_HOST", "127.0.0.1"),
        port=int(os.getenv("RAG_TTS_PORT", "8061")),
        rag_url=os.getenv("RAG_CHAT_URL", "http://127.0.0.1:1459/chat"),
        workspace_id=os.getenv("RAG_WORKSPACE_ID", "default"),
        system_prompt_id=os.getenv("RAG_SYSTEM_PROMPT_ID", "rag_answer"),
        output_dir=output_dir,
        tts_mode=os.getenv("RAG_TTS_MODE", "auto"),
        tts_device=os.getenv("RAG_TTS_DEVICE", "auto"),
        default_voice_id=os.getenv("RAG_TTS_DEFAULT_VOICE_ID", ""),
        asr_model=os.getenv("RAG_TTS_ASR_MODEL", "zipformer"),
        asr_repo_id=os.getenv("RAG_TTS_ASR_REPO_ID", "hynt/Zipformer-30M-RNNT-6000h"),
        asr_weights_dir=asr_weights_dir,
        asr_num_threads=int(os.getenv("RAG_TTS_ASR_NUM_THREADS", "1")),
        asr_hotwords_file=(
            _resolve_path(hotwords, base=_REPO_ROOT)
            if (hotwords := os.getenv("RAG_TTS_ASR_HOTWORDS_FILE", "").strip())
            else None
        ),
        asr_hotwords_score=float(os.getenv("RAG_TTS_ASR_HOTWORDS_SCORE", "2.0")),
        asr_max_active_paths=int(os.getenv("RAG_TTS_ASR_MAX_ACTIVE_PATHS", "32")),
        tts_pronunciation_file=(
            _resolve_path(lexicon, base=_REPO_ROOT)
            if (lexicon := os.getenv("RAG_TTS_PRONUNCIATION_FILE", "").strip())
            else None
        ),
        preload_asr=os.getenv("RAG_TTS_PRELOAD_ASR", "1").strip().lower() in {"1", "true", "yes", "on"},
        preload_tts=os.getenv("RAG_TTS_PRELOAD_TTS", "1").strip().lower() in {"1", "true", "yes", "on"},
        stream_segment_max_chars=int(os.getenv("RAG_TTS_SEGMENT_MAX_CHARS", "160")),
        stream_segment_min_chars=int(os.getenv("RAG_TTS_SEGMENT_MIN_CHARS", "20")),
        stream_segment_idle_ms=int(os.getenv("RAG_TTS_SEGMENT_IDLE_MS", "700")),
        stream_first_segment_min_chars=int(os.getenv("RAG_TTS_FIRST_SEGMENT_MIN_CHARS", "12")),
        stream_first_segment_max_chars=int(os.getenv("RAG_TTS_FIRST_SEGMENT_MAX_CHARS", "80")),
        tts_stream_pieces=os.getenv("RAG_TTS_STREAM_TTS", "1").strip().lower() not in {"0", "false", "no", "off"},
        rag_stream_read_timeout=int(os.getenv("RAG_TTS_RAG_READ_TIMEOUT", "40")),
        tts_workers=int(os.getenv("RAG_TTS_WORKERS", "1")),
        streaming_asr_backend=os.getenv("RAG_TTS_STREAMING_ASR_BACKEND", "vad_offline").strip().lower(),
        vad_model_path=_resolve_path(
            os.getenv("RAG_TTS_VAD_MODEL", str(_PACKAGE_ROOT / "resources" / "weights" / "vad" / "silero_vad.onnx")),
            base=_REPO_ROOT,
        ),
        vad_threshold=float(os.getenv("RAG_TTS_VAD_THRESHOLD", "0.5")),
        vad_min_silence_s=float(os.getenv("RAG_TTS_VAD_MIN_SILENCE_S", "0.5")),
        vad_min_speech_s=float(os.getenv("RAG_TTS_VAD_MIN_SPEECH_S", "0.25")),
        vad_max_speech_s=float(os.getenv("RAG_TTS_VAD_MAX_SPEECH_S", "20")),
        streaming_partial_interval_s=float(os.getenv("RAG_TTS_PARTIAL_INTERVAL_S", "0.6")),
        streaming_partial_max_window_s=float(os.getenv("RAG_TTS_PARTIAL_MAX_WINDOW_S", "10")),
        online_asr_dir=_resolve_path(
            os.getenv("RAG_TTS_ONLINE_ASR_DIR", str(_PACKAGE_ROOT / "resources" / "weights" / "streaming_zipformer")),
            base=_REPO_ROOT,
        ),
        online_decoding_method=os.getenv("RAG_TTS_ONLINE_DECODING", "greedy_search"),
        online_rule1_s=float(os.getenv("RAG_TTS_ONLINE_RULE1_S", "2.4")),
        online_rule2_s=float(os.getenv("RAG_TTS_ONLINE_RULE2_S", "0.8")),
        online_rule3_s=float(os.getenv("RAG_TTS_ONLINE_RULE3_S", "20")),
        online_hotwords_file=os.getenv("RAG_TTS_ONLINE_HOTWORDS_FILE", ""),
        preload_streaming_asr=os.getenv("RAG_TTS_PRELOAD_STREAMING_ASR", "0").strip().lower() in {"1", "true", "yes", "on"},
    )
