"""Route-level tests with the ASR/TTS service replaced by fakes."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_tts_app.api.dependencies import get_rag_tts_service
from rag_tts_app.api.routers.pipeline_stream import router


class FailingAsrService:
    def transcribe_audio_with_stats(self, payload, *, suffix):
        raise RuntimeError("decoder exploded")


def make_client(service) -> TestClient:
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_rag_tts_service] = lambda: service
    return TestClient(app)


def test_asr_failure_is_reported_as_sse_error_event():
    # Regression: the error generator used to reference `exc` after the except
    # block had ended, so the client got a NameError instead of this event.
    client = make_client(FailingAsrService())
    resp = client.post(
        "/api/pipeline/stt-rag-tts/stream",
        files={"audio": ("q.wav", b"RIFF....", "audio/wav")},
    )
    assert resp.status_code == 200
    assert "event: error" in resp.text
    assert "decoder exploded" in resp.text
