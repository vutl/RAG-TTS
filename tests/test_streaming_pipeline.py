"""End-to-end test of the custom streaming pipeline with a fake TTS and a fake RAG stream."""

from __future__ import annotations

import json
import random
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from rag_tts_app.core.settings import Settings
from rag_tts_app.services import streaming_pipeline_custom as pipeline
from rag_tts_app.services.speech_text import to_speech_text
from rag_tts_app.services.streaming_pipeline_models import StreamContext


ANSWER = (
    "Theo tài liệu, quy trình có ba bước. Bước một là lập hồ sơ đầy đủ. "
    "Bước hai là trình lãnh đạo phê duyệt. Bước ba là lưu trữ và báo cáo kết quả."
)


class FakeRagClient:
    def __init__(self, *a, **k):
        pass

    def iter_deltas(self, **kwargs):
        for i in range(0, len(ANSWER), 4):
            time.sleep(0.002)
            yield ANSWER[i : i + 4]


class FakeTTS:
    sample_rate = 24000

    def __init__(self):
        self.calls = 0
        self.lock = threading.Lock()

    def infer(self, *, text, voice, max_chars, temperature):
        with self.lock:
            self.calls += 1
        # Random latency so workers finish out of order.
        time.sleep(random.uniform(0.0, 0.05))
        return np.zeros(int(self.sample_rate * 0.1), dtype=np.float32)


class FakeService:
    def __init__(self, fail_init=False):
        self.fail_init = fail_init
        self.runtime = SimpleNamespace(tts=FakeTTS())

    def initialize(self):
        if self.fail_init:
            raise RuntimeError("CUDA out of memory")
        return self.runtime

    def speech_text(self, raw_text):
        return to_speech_text(raw_text)

    def _choose_voice(self, runtime, voice_id):
        return "Binh", object()


def parse(frames):
    events = []
    for frame in frames:
        lines = frame.strip().split("\n")
        name = lines[0].removeprefix("event: ")
        data = json.loads(lines[1].removeprefix("data: "))
        events.append((name, data))
    return events


def run(service, workers=3, request_t0=None):
    ctx = StreamContext(
        question="q", workspace_id="ws", document_ids=[], system_prompt_id="rag_answer",
        history=[], voice_id=None, max_chars=256, temperature=0.7, timeout=30,
        tts_workers=workers, request_t0=request_t0,
    )
    return parse(list(pipeline._event_stream(service=service, settings=Settings(), context=ctx)))


@pytest.fixture(autouse=True)
def fake_rag(monkeypatch):
    monkeypatch.setattr(pipeline, "RagStreamClient", FakeRagClient)


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_audio_is_emitted_in_segment_order(workers):
    events = run(FakeService(), workers=workers)
    seg_ids = [d["segment_id"] for n, d in events if n == "tts_chunk"]
    n_segments = len([1 for n, _ in events if n == "rag_segment"])
    assert n_segments >= 4
    assert seg_ids == list(range(n_segments))
    name, done = events[-1]
    assert name == "done"
    assert done["answer"] == ANSWER
    assert done["counters"]["errors"] == 0
    assert done["timings"]["first_audio_ms"] is not None


def test_e2e_timing_uses_request_clock():
    t0 = time.perf_counter() - 1.0  # pretend upload + ASR took 1 s
    done = run(FakeService(), request_t0=t0)[-1][1]
    assert done["timings"]["e2e_first_audio_ms"] >= 1000.0
    assert done["timings"]["e2e_first_audio_ms"] > done["timings"]["first_audio_ms"]


def test_tts_init_failure_reports_error_and_does_not_hang():
    started = time.perf_counter()
    events = run(FakeService(fail_init=True))
    assert time.perf_counter() - started < 2.0
    assert events[0][0] == "error" and events[0][1]["stage"] == "tts_init"
    assert events[-1][0] == "done"


class FakeStreamingTTS(FakeTTS):
    """VieNeu-like infer_stream: several short pieces per segment, random pace."""

    def infer_stream(self, *, text, voice, max_chars, temperature):
        with self.lock:
            self.calls += 1
        for _ in range(3):
            time.sleep(random.uniform(0.0, 0.02))
            yield np.zeros(int(self.sample_rate * 0.05), dtype=np.float32)


@pytest.mark.parametrize("workers", [1, 3])
def test_streamed_pieces_keep_segment_and_piece_order(workers):
    service = FakeService()
    service.runtime = SimpleNamespace(tts=FakeStreamingTTS())
    events = run(service, workers=workers)
    chunks = [(d["segment_id"], d["chunk_index"]) for n, d in events if n == "tts_chunk"]
    n_segments = len([1 for n, _ in events if n == "rag_segment"])
    assert chunks == [(s, i) for s in range(n_segments) for i in range(3)]
    assert {d["synth_method"] for n, d in events if n == "tts_chunk"} == {"infer_stream"}
    done_events = [d for n, d in events if n == "tts_segment_done"]
    assert all(d["emitted_chunks"] == 3 and d["first_piece_ms"] is not None for d in done_events)
    assert events[-1][1]["counters"]["errors"] == 0


def test_stream_pieces_can_be_turned_off(monkeypatch):
    service = FakeService()
    service.runtime = SimpleNamespace(tts=FakeStreamingTTS())
    monkeypatch.setattr(pipeline, "Settings", Settings)
    ctx = StreamContext(question="q", workspace_id="ws", document_ids=[], system_prompt_id="rag_answer",
                        history=[], voice_id=None, max_chars=256, temperature=0.7, timeout=30, tts_workers=2)
    events = parse(list(pipeline._event_stream(service=service, settings=Settings(tts_stream_pieces=False), context=ctx)))
    assert {d["synth_method"] for n, d in events if n == "tts_chunk"} == {"infer_segment"}
