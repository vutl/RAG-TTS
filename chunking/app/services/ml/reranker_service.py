from __future__ import annotations

import gc
import logging
import threading
import time

from sentence_transformers import CrossEncoder, SentenceTransformer
from sentence_transformers.util import cos_sim
import torch

from app.core.config import settings

logger = logging.getLogger(__name__)

RERANKER_MODES = ("bi_encoder", "cross_encoder", "none")


class RerankerService:
    def __init__(
        self,
        model_path: str | None = None,
        *,
        idle_timeout_seconds: int | None = None,
        cleanup_check_interval_seconds: int = 30,
        mode: str | None = None,
    ) -> None:
        self.model_path = model_path or settings.model.reranker_model_path
        self.idle_timeout_seconds = (
            idle_timeout_seconds
            if idle_timeout_seconds is not None
            else settings.model.reranker_idle_timeout_seconds
        )
        self.cleanup_check_interval_seconds = cleanup_check_interval_seconds
        self.mode = (mode or settings.RERANKER_MODE).strip().lower()
        if self.mode not in RERANKER_MODES:
            raise ValueError(f"RERANKER_MODE must be one of {RERANKER_MODES}, got {self.mode!r}")
        self._model = None
        self._last_used_at = 0.0
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._cleanup_thread = threading.Thread(
            target=self._cleanup_loop,
            name="reranker-idle-cleanup",
            daemon=True,
        )
        self._cleanup_thread.start()

    @property
    def model(self):
        with self._lock:
            if self._model is None:
                max_len = settings.RERANKER_MAX_SEQ_LENGTH
                if self.mode == "cross_encoder":
                    self._model = CrossEncoder(self.model_path, max_length=max_len if max_len and max_len > 0 else None)
                else:
                    self._model = SentenceTransformer(self.model_path)
                    if max_len and max_len > 0:
                        self._model.max_seq_length = max_len
                logger.info("Reranker model loaded: %s (mode=%s, max_length=%s)", self.model_path, self.mode, max_len)
            self._last_used_at = time.monotonic()
            return self._model

    def rerank(self, question: str, texts: list[str], top_k: int) -> list[int]:
        with self._lock:
            if not texts:
                return []

            if self.mode == "none":
                return list(range(min(top_k, len(texts))))

            model = self.model
            if self.mode == "cross_encoder":
                scores = model.predict([(question, text) for text in texts])
                scored_indices = list(enumerate(float(score) for score in scores))
            else:
                question_embedding = model.encode(question, convert_to_tensor=True)
                text_embeddings = model.encode(texts, convert_to_tensor=True)
                similarities = cos_sim(question_embedding, text_embeddings)[0]
                scored_indices = list(enumerate(similarities.tolist()))
            scored_indices.sort(key=lambda item: item[1], reverse=True)
            self._last_used_at = time.monotonic()
            return [index for index, _score in scored_indices[:top_k]]

    def cleanup(self) -> None:
        with self._lock:
            self._cleanup_locked()

    def shutdown(self) -> None:
        self._stop_event.set()
        self.cleanup()

    def _cleanup_loop(self) -> None:
        if self.idle_timeout_seconds <= 0:
            return

        while not self._stop_event.wait(self.cleanup_check_interval_seconds):
            with self._lock:
                if self._model is None or self._last_used_at <= 0:
                    continue
                idle_seconds = time.monotonic() - self._last_used_at
                if idle_seconds < self.idle_timeout_seconds:
                    continue
                logger.info(
                    "Reranker model idle for %.0fs, unloading to free memory.",
                    idle_seconds,
                )
                self._cleanup_locked()

    def _cleanup_locked(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            self._last_used_at = 0.0

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
