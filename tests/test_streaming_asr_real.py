"""Integration test with the real Silero VAD + Vietnamese Zipformer (sherpa-onnx).

Skipped unless these are set:
  RAG_TTS_TEST_ZIPFORMER_DIR   folder with encoder/decoder/joiner (*.int8.onnx), bpe.model
  RAG_TTS_TEST_VAD_MODEL       silero_vad.onnx
  RAG_TTS_TEST_WAVS            comma-separated 16 kHz mono wavs, one Vietnamese question each
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

sherpa_onnx = pytest.importorskip("sherpa_onnx")
sf = pytest.importorskip("soundfile")

ZDIR = os.getenv("RAG_TTS_TEST_ZIPFORMER_DIR")
VAD = os.getenv("RAG_TTS_TEST_VAD_MODEL")
WAVS = [w for w in os.getenv("RAG_TTS_TEST_WAVS", "").split(",") if w]

pytestmark = pytest.mark.skipif(not (ZDIR and VAD and WAVS), reason="real model paths not configured")


def build_offline(zdir: Path):
    pick = lambda p: str(sorted(zdir.glob(p))[0])  # noqa: E731
    tokens = zdir / "tokens.txt"
    if not tokens.exists():
        import sentencepiece as spm

        sp = spm.SentencePieceProcessor(model_file=str(zdir / "bpe.model"))
        tokens.write_text("".join(f"{sp.id_to_piece(i)} {i}\n" for i in range(sp.vocab_size())), encoding="utf-8")
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=pick("encoder-*.int8.onnx"), decoder=pick("decoder-*.int8.onnx"), joiner=pick("joiner-*.int8.onnx"),
        tokens=str(tokens), bpe_vocab=str(zdir / "bpe.model"), modeling_unit="bpe",
        num_threads=2, sample_rate=16000, feature_dim=80, provider="cpu",
    )

    def transcribe(samples):
        s = rec.create_stream()
        s.accept_waveform(16000, samples)
        rec.decode_stream(s)
        return s.result.text.strip().lower()

    return transcribe


def test_vad_offline_streaming_on_real_vietnamese_speech():
    from rag_tts_app.services.streaming_asr.sessions import OfflineVadSession
    from rag_tts_app.services.streaming_asr.vad import SileroVad

    transcribe = build_offline(Path(ZDIR))
    gap = np.zeros(16000, dtype=np.float32)
    clips = [sf.read(w, dtype="float32")[0] for w in WAVS]
    audio = np.concatenate([gap] + [x for c in clips for x in (c, gap)])
    offline_refs = [transcribe(c) for c in clips]

    sess = OfflineVadSession(transcribe, SileroVad(VAD, min_silence_s=0.5), partial_interval_s=0.6)
    events = []
    for i in range(0, len(audio), 1600):
        events += sess.accept(audio[i : i + 1600])
    events += sess.finish()

    finals = [e for e in events if e.type == "final"]
    partials = [e for e in events if e.type == "partial"]
    for e in events:
        print(f"{e.type:7s} seg={e.segment_id} [{e.start_s:5.2f}-{e.end_s:5.2f}] {e.decode_ms:6.1f} ms  {e.text}")
    assert len(finals) == len(clips)
    assert partials, "expected partial results while speaking"
    # Streaming finals should match decoding each clip offline (VAD cuts at the right places)
    for f, ref in zip(finals, offline_refs):
        assert f.text == ref
