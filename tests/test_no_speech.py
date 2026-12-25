"""Uploads without speech (silence, noise, empty or header-only files, very short clips)."""

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_tts_app.api.dependencies import get_rag_tts_service
from rag_tts_app.api.routers.pipeline_stream import router
from rag_tts_app.services.asr_zipformer_service import MIN_DECODE_S, ZipformerAsrService

SR = 16000


class _Stream:
    def __init__(self, rec):
        self.rec, self.result = rec, None

    def accept_waveform(self, sr, samples):
        # like the real encoder: fewer than ~0.1 s of samples is an ONNX Runtime error
        if len(samples) < 1600:
            raise RuntimeError("Invalid input shape: {0,80}")
        self.rec.lengths.append(len(samples))
        self.result = type("R", (), {"text": self.rec.text})()


class _Recognizer:
    def __init__(self, text="XIN CHÀO"):
        self.text, self.lengths = text, []

    def create_stream(self):
        return _Stream(self)

    def decode_stream(self, stream):
        pass


def _service(tmp_path, text="XIN CHÀO"):
    svc = ZipformerAsrService(repo_id="x", local_dir=tmp_path)
    svc._recognizer = _Recognizer(text)
    return svc


def test_silence_token_is_not_a_transcript(tmp_path):
    # On silence and noise the model outputs "<" (a piece of its vocabulary).
    assert _service(tmp_path, " <").transcribe_samples(np.zeros(SR, np.float32)) == ""
    assert _service(tmp_path, "NGƯỜI < LAO ĐỘNG").transcribe_samples(np.zeros(SR, np.float32)) == "người lao động"


def test_empty_and_very_short_audio_do_not_crash(tmp_path):
    svc = _service(tmp_path)
    assert svc.transcribe_samples(np.zeros(0, np.float32)) == ""
    assert svc._recognizer.lengths == []
    assert svc.transcribe_samples(np.zeros(800, np.float32)) == "xin chào"  # 50 ms: zero-padded
    assert svc._recognizer.lengths == [int(MIN_DECODE_S * SR)]


class _NoSpeechService:
    def transcribe_audio_with_stats(self, payload, *, suffix):
        return "", {"audio_s": 10.0, "load_s": 0.0, "decode_s": 0.1, "rtf": 0.01}

    def initialize(self):  # the RAG/TTS pipeline must not start
        raise AssertionError("pipeline started for an empty transcript")


def test_no_speech_upload_ends_with_a_clear_error_and_no_answer(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_TTS_OUTPUT_DIR", str(tmp_path))
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_rag_tts_service] = lambda: _NoSpeechService()
    resp = TestClient(app).post(
        "/api/pipeline/stt-rag-tts/stream",
        data={"workspace_id": "ws"},
        files={"audio": ("silence.wav", b"RIFF....", "audio/wav")},
    )
    assert resp.status_code == 200
    assert "event: asr_done" in resp.text
    assert "event: error" in resp.text and "No speech recognized" in resp.text
    assert "rag_delta" not in resp.text and "pipeline started" not in resp.text


def test_empty_upload_is_a_400():
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_rag_tts_service] = lambda: _NoSpeechService()
    resp = TestClient(app).post("/api/pipeline/stt-rag-tts/stream", files={"audio": ("q.wav", b"", "audio/wav")})
    assert resp.status_code == 400 and "Empty audio file" in resp.text
