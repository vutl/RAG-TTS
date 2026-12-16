"""Builds streaming ASR sessions. Models are loaded once per process and shared;
each WebSocket connection gets its own session (its own VAD / decoder stream)."""

from __future__ import annotations

import glob
import logging
import urllib.request
from pathlib import Path
from threading import Lock
from typing import Any

from rag_tts_app.core.settings import Settings
from rag_tts_app.services.streaming_asr.sessions import OfflineVadSession, OnlineTransducerSession, StreamingAsrSession
from rag_tts_app.services.streaming_asr.vad import EnergyVad, SileroVad


logger = logging.getLogger(__name__)

SILERO_VAD_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
BACKENDS = ("vad_offline", "online")


class StreamingAsrEngine:
    def __init__(self, settings: Settings, offline_asr: Any) -> None:
        """offline_asr: object with ``transcribe_samples(np.ndarray) -> str``
        (ZipformerAsrService), used by the ``vad_offline`` backend."""
        self.settings = settings
        self.backend = settings.streaming_asr_backend
        if self.backend not in BACKENDS:
            raise ValueError(f"RAG_TTS_STREAMING_ASR_BACKEND must be one of {BACKENDS}, got {self.backend!r}")
        self._offline_asr = offline_asr
        self._online_recognizer: Any | None = None
        self._vad_model: str | None = None
        self._lock = Lock()

    # -- public ---------------------------------------------------------------
    def initialize(self) -> None:
        with self._lock:
            if self.backend == "online":
                if self._online_recognizer is None:
                    self._online_recognizer = self._build_online_recognizer()
            else:
                self._offline_asr.initialize()
                if self._vad_model is None:
                    self._vad_model = self._ensure_vad_model()

    def new_session(self) -> StreamingAsrSession:
        self.initialize()
        s = self.settings
        if self.backend == "online":
            return OnlineTransducerSession(self._online_recognizer)
        return OfflineVadSession(
            self._offline_asr.transcribe_samples,
            self._new_vad(),
            partial_interval_s=s.streaming_partial_interval_s,
            partial_max_window_s=s.streaming_partial_max_window_s,
        )

    def describe(self) -> dict:
        s = self.settings
        info = {"backend": self.backend, "sample_rate": 16000, "encoding": "pcm_s16le", "channels": 1}
        if self.backend == "vad_offline":
            info.update(
                model=s.asr_repo_id,
                vad="silero" if self._vad_model else "energy",
                vad_min_silence_s=s.vad_min_silence_s,
                partial_interval_s=s.streaming_partial_interval_s,
            )
        else:
            info.update(model=str(s.online_asr_dir), rule2_min_trailing_silence=s.online_rule2_s)
        return info

    # -- internals ------------------------------------------------------------
    def _new_vad(self):
        s = self.settings
        if self._vad_model:
            return SileroVad(
                self._vad_model,
                threshold=s.vad_threshold,
                min_silence_s=s.vad_min_silence_s,
                min_speech_s=s.vad_min_speech_s,
                max_speech_s=s.vad_max_speech_s,
            )
        return EnergyVad(min_silence_s=s.vad_min_silence_s, max_speech_s=s.vad_max_speech_s)

    def _ensure_vad_model(self) -> str | None:
        path = Path(self.settings.vad_model_path)
        if path.exists():
            return str(path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            logger.info("downloading Silero VAD to %s", path)
            urllib.request.urlretrieve(SILERO_VAD_URL, path)
            return str(path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Silero VAD unavailable (%s); falling back to energy VAD", exc)
            return None

    def _build_online_recognizer(self):
        import sherpa_onnx

        s = self.settings
        model_dir = Path(s.online_asr_dir)
        if not model_dir.is_dir():
            raise RuntimeError(
                "online backend needs a streaming transducer: set RAG_TTS_ONLINE_ASR_DIR to a folder "
                "with encoder*.onnx, decoder*.onnx, joiner*.onnx, tokens.txt"
            )

        def pick(pattern: str) -> str:
            files = sorted(glob.glob(str(model_dir / pattern)))
            if not files:
                raise RuntimeError(f"missing {pattern} in {model_dir}")
            return next((f for f in files if ".int8." in f), files[0])

        bpe = model_dir / "bpe.model"
        return sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(model_dir / "tokens.txt"),
            encoder=pick("encoder*.onnx"),
            decoder=pick("decoder*.onnx"),
            joiner=pick("joiner*.onnx"),
            num_threads=s.asr_num_threads,
            sample_rate=16000,
            feature_dim=80,
            decoding_method=s.online_decoding_method,
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=s.online_rule1_s,
            rule2_min_trailing_silence=s.online_rule2_s,
            rule3_min_utterance_length=s.online_rule3_s,
            hotwords_file=s.online_hotwords_file,
            modeling_unit="bpe" if bpe.exists() else "cjkchar",
            bpe_vocab=str(bpe) if bpe.exists() else "",
            provider="cpu",
        )
