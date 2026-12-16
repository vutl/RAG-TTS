from __future__ import annotations

import glob
from io import BytesIO
from pathlib import Path
import tempfile
from threading import Lock
import time
from typing import Any

from huggingface_hub import snapshot_download
import numpy as np
import torch
import torchaudio

try:
    import sentencepiece as spm
except ImportError:
    spm = None

try:
    import sherpa_onnx

    SHERPA_AVAILABLE = True
except ImportError:
    sherpa_onnx = None
    SHERPA_AVAILABLE = False


class ZipformerAsrService:
    """Zipformer ASR runtime with local checkpoint cache and warm reuse."""

    def __init__(self, *, repo_id: str, local_dir: Path, num_threads: int = 4) -> None:
        self.repo_id = repo_id
        self.local_dir = local_dir
        self.num_threads = num_threads
        self._lock = Lock()
        self._recognizer: Any | None = None

    def initialize(self) -> None:
        with self._lock:
            if self._recognizer is not None:
                return

            if not SHERPA_AVAILABLE:
                raise RuntimeError("sherpa-onnx not available. Install with: pip install sherpa-onnx")
            if spm is None:
                raise RuntimeError("sentencepiece not available. Install with: pip install sentencepiece")

            model_dir = self._resolve_model_dir()
            encoder_files = sorted(glob.glob(str(model_dir / "encoder-*.onnx")))
            decoder_files = sorted(glob.glob(str(model_dir / "decoder-*.onnx")))
            joiner_files = sorted(glob.glob(str(model_dir / "joiner-*.onnx")))
            bpe_vocab = model_dir / "bpe.model"
            tokens_path = model_dir / "tokens.txt"

            if not encoder_files or not decoder_files or not joiner_files or not bpe_vocab.exists():
                raise RuntimeError(f"Missing required Zipformer ONNX files under: {model_dir}")

            encoder = next((p for p in encoder_files if ".int8.onnx" in p), encoder_files[0])
            decoder = next((p for p in decoder_files if ".int8.onnx" in p), decoder_files[0])
            joiner = next((p for p in joiner_files if ".int8.onnx" in p), joiner_files[0])

            if not tokens_path.exists():
                processor = spm.SentencePieceProcessor(model_file=str(bpe_vocab))
                with tokens_path.open("w", encoding="utf-8") as f:
                    for idx in range(processor.vocab_size()):
                        f.write(f"{processor.id_to_piece(idx)} {idx}\n")

            self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=encoder,
                decoder=decoder,
                joiner=joiner,
                tokens=str(tokens_path),
                bpe_vocab=str(bpe_vocab),
                modeling_unit="bpe",
                num_threads=self.num_threads,
                sample_rate=16000,
                feature_dim=80,
                provider="cpu",
            )

    def transcribe_audio_bytes(self, audio_bytes: bytes, suffix: str = ".wav") -> str:
        text, _ = self.transcribe_audio_bytes_with_stats(audio_bytes, suffix=suffix)
        return text

    def transcribe_audio_bytes_with_stats(self, audio_bytes: bytes, suffix: str = ".wav") -> tuple[str, dict[str, float]]:
        """Return (transcript, stats). stats splits load/resample time from decode time
        and reports the real-time factor: rtf = decode_s / audio_s (< 1 is faster than real time)."""
        self.initialize()
        if self._recognizer is None:
            raise RuntimeError("Zipformer recognizer is not initialized")

        load_t0 = time.perf_counter()
        # torchaudio file-like support can vary by backend; temp file path is safer.
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
            tmp.write(audio_bytes)
            tmp.flush()
            waveform, sample_rate = torchaudio.load(tmp.name)

        if waveform.dim() != 2:
            raise ValueError("Unexpected audio tensor shape")

        # Model expects 16 kHz mono float32 (80-dim fbank is computed inside sherpa-onnx).
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if sample_rate != 16000:
            waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)
            sample_rate = 16000

        wav_np = waveform.squeeze(0).cpu().numpy().astype(np.float32)
        load_s = time.perf_counter() - load_t0

        decode_t0 = time.perf_counter()
        # A fresh stream per request: the recognizer is shared, the stream is not.
        stream = self._recognizer.create_stream()
        stream.accept_waveform(sample_rate, wav_np)
        self._recognizer.decode_stream(stream)
        result = stream.result
        decode_s = time.perf_counter() - decode_t0

        audio_s = len(wav_np) / float(sample_rate)
        stats = {
            "audio_s": audio_s,
            "load_s": load_s,
            "decode_s": decode_s,
            "rtf": decode_s / audio_s if audio_s > 0 else 0.0,
        }
        return str(result.text if result else "").strip().lower(), stats

    def transcribe_samples(self, samples: np.ndarray, sample_rate: int = 16000) -> str:
        """Decode float32 mono samples already in memory (used by streaming ASR)."""
        self.initialize()
        if self._recognizer is None:
            raise RuntimeError("Zipformer recognizer is not initialized")
        stream = self._recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples.astype(np.float32, copy=False))
        self._recognizer.decode_stream(stream)
        result = stream.result
        return str(result.text if result else "").strip().lower()

    def _resolve_model_dir(self) -> Path:
        model_dir = self.local_dir
        model_dir.mkdir(parents=True, exist_ok=True)

        if self._has_required_files(model_dir):
            return model_dir

        snapshot_download(
            repo_id=self.repo_id,
            local_dir=str(model_dir),
            allow_patterns=[
                "encoder-*.onnx",
                "decoder-*.onnx",
                "joiner-*.onnx",
                "bpe.model",
                "tokens.txt",
            ],
        )
        return model_dir

    @staticmethod
    def _has_required_files(model_dir: Path) -> bool:
        has_encoder = bool(glob.glob(str(model_dir / "encoder-*.onnx")))
        has_decoder = bool(glob.glob(str(model_dir / "decoder-*.onnx")))
        has_joiner = bool(glob.glob(str(model_dir / "joiner-*.onnx")))
        has_bpe = (model_dir / "bpe.model").exists()
        return has_encoder and has_decoder and has_joiner and has_bpe
