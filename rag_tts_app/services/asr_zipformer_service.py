from __future__ import annotations

import glob
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
from threading import Lock
import time
from typing import Any

from huggingface_hub import snapshot_download
import numpy as np
import soundfile as sf
import torch
import torchaudio

from rag_tts_app.services.asr_hotwords import (
    AsrTerm,
    apply_canonical,
    load_terms,
    sherpa_hotword_lines,
    write_bpe_vocab,
)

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


def decode_audio_bytes(audio_bytes: bytes, target_sr: int = 16000) -> np.ndarray:
    """Decode an uploaded file to mono float32 at ``target_sr``.

    WAV/FLAC/OGG are decoded in memory with soundfile. Anything else (browser
    recordings are webm/opus) goes through the ffmpeg CLI over pipes. This avoids
    ``torchaudio.load``, which needs torchcodec from torchaudio 2.9 on, and temp
    files, which cannot be reopened by name on Windows while still open.
    """
    try:
        data, sr = sf.read(BytesIO(audio_bytes), dtype="float32", always_2d=True)
        wav = data.mean(axis=1)
    except (sf.LibsndfileError, RuntimeError, TypeError):
        wav, sr = _ffmpeg_decode(audio_bytes, target_sr), target_sr

    if sr != target_sr and len(wav):
        wav = torchaudio.functional.resample(torch.from_numpy(wav), sr, target_sr).numpy()
    return np.ascontiguousarray(wav, dtype=np.float32)


def _ffmpeg_decode(audio_bytes: bytes, target_sr: int) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("Cannot decode this audio format: install FFmpeg (needed for browser webm/opus uploads)")
    proc = subprocess.run(
        [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
         "-ac", "1", "-ar", str(target_sr), "-f", "f32le", "pipe:1"],
        input=audio_bytes,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed to decode audio: {proc.stderr.decode(errors='replace').strip()[:300]}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


# The offline Zipformer decodes its whole input at once, so memory grows with length.
# Measured (int8, 1 thread, peak private memory): 2.0 / 3.6 / 4.7 / 6.8 GB at 30 / 60 / 90 /
# 120 s of audio (about 50 MB per second); 4-6 min inputs exhausted a 32 GB machine. Uploads are
# therefore decoded in pieces. On long-form test audio, 30 s pieces cut at the quietest
# frame matched caption-cue segmentation in WER.
MAX_DECODE_S = 30.0
# The encoder's input convolutions need about 0.1 s of audio: shorter input (an empty or
# header-only upload, a 50 ms tail piece) made ONNX Runtime raise "Invalid input shape".
# Shorter pieces are zero-padded to this length; empty ones are skipped.
MIN_DECODE_S = 0.15


def split_long_audio(
    samples: np.ndarray,
    sample_rate: int = 16000,
    max_s: float = MAX_DECODE_S,
    search_s: float = 5.0,
    frame_s: float = 0.05,
) -> list[np.ndarray]:
    """Cut audio longer than ``max_s`` into pieces of at most ``max_s``. Each cut is at the
    quietest ``frame_s`` frame in the last ``search_s`` of the window (usually a pause
    between words), so few words are split. Short audio is returned as one piece."""
    max_n, frame = int(max_s * sample_rate), max(1, int(frame_s * sample_rate))
    pieces, start = [], 0
    while len(samples) - start > max_n:
        lo, hi = start + max(0, int((max_s - search_s) * sample_rate)), start + max_n
        n = (hi - lo) // frame
        if n == 0:
            cut = hi
        else:
            energy = (samples[lo : lo + n * frame].astype(np.float64).reshape(n, frame) ** 2).mean(axis=1)
            cut = lo + int(np.argmin(energy)) * frame + frame // 2
        pieces.append(samples[start:cut])
        start = cut
    pieces.append(samples[start:])
    return pieces


class ZipformerAsrService:
    """Zipformer ASR runtime with local checkpoint cache and warm reuse."""

    def __init__(
        self,
        *,
        repo_id: str,
        local_dir: Path,
        num_threads: int = 4,
        hotwords_file: Path | None = None,
        hotwords_score: float = 2.0,
        max_active_paths: int = 32,
    ) -> None:
        """With ``hotwords_file`` (see ``asr_hotwords``), decoding switches from
        greedy search to modified beam search with contextual biasing, and the
        terms' spoken forms are rewritten to their canonical spelling."""
        self.repo_id = repo_id
        self.local_dir = local_dir
        self.num_threads = num_threads
        self.hotwords_file = Path(hotwords_file) if hotwords_file else None
        self.hotwords_score = hotwords_score
        self.max_active_paths = max_active_paths
        self.terms: list[AsrTerm] = load_terms(self.hotwords_file) if self.hotwords_file else []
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

            decoding: dict[str, Any] = {}
            if self.terms:
                # sherpa reads hotwords through a text vocabulary, not bpe.model.
                hotwords_path = model_dir / "hotwords.sherpa.txt"
                hotwords_path.write_text("\n".join(sherpa_hotword_lines(self.terms)) + "\n", encoding="utf-8")
                decoding = dict(
                    decoding_method="modified_beam_search",
                    max_active_paths=self.max_active_paths,
                    hotwords_file=str(hotwords_path),
                    hotwords_score=self.hotwords_score,
                    bpe_vocab=str(write_bpe_vocab(bpe_vocab, model_dir / "bpe.vocab")),
                    modeling_unit="bpe",
                )

            self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=encoder,
                decoder=decoder,
                joiner=joiner,
                tokens=str(tokens_path),
                num_threads=self.num_threads,
                sample_rate=16000,
                feature_dim=80,
                provider="cpu",
                **decoding,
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
        # Model expects 16 kHz mono float32 (80-dim fbank is computed inside sherpa-onnx).
        wav_np = decode_audio_bytes(audio_bytes, target_sr=16000)
        sample_rate = 16000
        load_s = time.perf_counter() - load_t0

        decode_t0 = time.perf_counter()
        text = self._decode(wav_np, sample_rate)
        decode_s = time.perf_counter() - decode_t0

        audio_s = len(wav_np) / float(sample_rate)
        stats = {
            "audio_s": audio_s,
            "load_s": load_s,
            "decode_s": decode_s,
            "rtf": decode_s / audio_s if audio_s > 0 else 0.0,
        }
        return self._postprocess(text), stats

    def transcribe_samples(self, samples: np.ndarray, sample_rate: int = 16000) -> str:
        """Decode float32 mono samples already in memory (used by streaming ASR)."""
        self.initialize()
        if self._recognizer is None:
            raise RuntimeError("Zipformer recognizer is not initialized")
        return self._postprocess(self._decode(samples.astype(np.float32, copy=False), sample_rate))

    def _decode(self, samples: np.ndarray, sample_rate: int) -> str:
        """Decode in pieces of at most MAX_DECODE_S (see split_long_audio).
        A fresh stream per piece: the recognizer is shared, the stream is not."""
        texts = []
        min_n = int(MIN_DECODE_S * sample_rate)
        for piece in split_long_audio(samples, sample_rate):
            if len(piece) == 0:
                continue
            if len(piece) < min_n:
                piece = np.concatenate([piece, np.zeros(min_n - len(piece), dtype=np.float32)])
            stream = self._recognizer.create_stream()
            stream.accept_waveform(sample_rate, piece)
            self._recognizer.decode_stream(stream)
            result = stream.result
            if result and str(result.text).strip():
                texts.append(str(result.text).strip())
        return " ".join(texts)

    def _postprocess(self, text: str) -> str:
        # The vocabulary has "<" / ">" pieces; on silence or noise the model outputs "<".
        # Words without a letter or digit are dropped, so no-speech audio gives "".
        text = " ".join(w for w in str(text).lower().split() if any(ch.isalnum() for ch in w))
        return apply_canonical(text, self.terms) if self.terms else text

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
