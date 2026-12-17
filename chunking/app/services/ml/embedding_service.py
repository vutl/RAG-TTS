import asyncio
import gc
import logging
import threading
import time
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer
import torch

from app.core.config import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(
        self,
        model_path: str = None,
        *,
        idle_timeout_seconds: int | None = None,
        cleanup_check_interval_seconds: int = 30,
    ):
        self.model_path = model_path or settings.model.embedding_model_path
        self.idle_timeout_seconds = (
            idle_timeout_seconds
            if idle_timeout_seconds is not None
            else settings.model.embedding_idle_timeout_seconds
        )
        self.cleanup_check_interval_seconds = cleanup_check_interval_seconds
        self._model = None
        self._last_used_at = 0.0
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._cleanup_thread = threading.Thread(
            target=self._cleanup_loop,
            name="embedding-idle-cleanup",
            daemon=True,
        )
        self._cleanup_thread.start()

    @property
    def model(self):
        with self._lock:
            if self._model is None:
                self._model = SentenceTransformer(self.model_path)
                logger.info("Embedding model loaded: %s", self.model_path)
            self._last_used_at = time.monotonic()
            return self._model

    def encode(self, texts: List[str], batch_size: int = 8) -> List[List[float]]:
        with self._lock:
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            self._last_used_at = time.monotonic()
            return [
                emb.tolist() if isinstance(emb, np.ndarray) else emb
                for emb in embeddings
            ]

    async def encode_async(self, texts: List[str], batch_size: int = 8) -> List[List[float]]:
        return await asyncio.to_thread(self.encode, texts, batch_size)

    def cleanup(self):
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
                    "Embedding model idle for %.0fs, unloading to free memory.",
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
