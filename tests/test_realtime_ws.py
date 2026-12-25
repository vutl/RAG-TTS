"""WebSocket endpoints with a fake ASR engine and a fake RAG/TTS pipeline."""

from __future__ import annotations

import json
import time

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_tts_app.api import dependencies
from rag_tts_app.api.routers import realtime
from rag_tts_app.services.streaming_asr.events import AsrEvent

SR = 16000


class ScriptedSession:
    """Emits scripted ASR events keyed by the number of audio frames received."""

    def __init__(self, script):
        self.script = script
        self.n = 0

    def accept(self, samples):
        self.n += 1
        return self.script.get(self.n, [])

    def finish(self):
        return self.script.get("finish", [])


class FakeEngine:
    def __init__(self, script):
        self.script = script

    def new_session(self):
        return ScriptedSession(self.script)

    def describe(self):
        return {"backend": "fake"}


def pcm(sec=0.1):
    return (np.zeros(int(sec * SR), dtype="<i2")).tobytes()


def make_client(engine, monkeypatch, pipeline=None):
    app = FastAPI()
    app.include_router(realtime.router, prefix="/api")
    app.dependency_overrides[dependencies.get_streaming_asr_engine] = lambda: engine
    app.dependency_overrides[dependencies.get_rag_tts_service] = lambda: object()
    if pipeline is not None:
        monkeypatch.setattr(realtime, "iter_pipeline_events", pipeline)
    return TestClient(app)


def recv_until(ws, kind, limit=200):
    seen = []
    for _ in range(limit):
        m = json.loads(ws.receive_text())
        seen.append(m)
        if m["type"] == kind:
            return seen
    raise AssertionError(f"no {kind} in {seen}")


def test_asr_stream_partial_final_done(monkeypatch):
    script = {
        2: [AsrEvent("partial", "xin", 0, 0.0, 0.2, 5.0)],
        4: [AsrEvent("final", "xin chào", 0, 0.0, 0.3, 7.0)],
        "finish": [AsrEvent("final", "tạm biệt", 1, 0.5, 0.6, 3.0)],
    }
    client = make_client(FakeEngine(script), monkeypatch)
    with client.websocket_connect("/api/asr/stream") as ws:
        assert json.loads(ws.receive_text())["type"] == "ready"
        ws.send_text(json.dumps({"type": "start", "sample_rate": 16000}))
        for _ in range(6):
            ws.send_bytes(pcm())
        ws.send_text(json.dumps({"type": "stop"}))
        msgs = recv_until(ws, "done")
    kinds = [(m["type"], m.get("text")) for m in msgs]
    assert kinds == [("partial", "xin"), ("final", "xin chào"), ("final", "tạm biệt"), ("done", None)]
    final = msgs[1]
    # lag is measured against the arrival of the audio at end_s (0.3 s = 3rd frame)
    assert final["lag_ms"] is not None and final["lag_ms"] >= 0


def test_asr_stream_rejects_wrong_sample_rate(monkeypatch):
    client = make_client(FakeEngine({}), monkeypatch)
    with client.websocket_connect("/api/asr/stream") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "start", "sample_rate": 48000}))
        msg = json.loads(ws.receive_text())
    assert msg["type"] == "error" and "16000" in msg["message"]


def fake_pipeline(*, service, settings, context):
    """Answers slowly, chunk by chunk, and honours cancel like the real pipeline."""
    yield "rag_delta", {"delta": "Trả lời", "answer_so_far": "Trả lời"}
    for i in range(30):
        if context.cancel.is_set():
            yield "done", {"answer": "Trả lời", "cancelled": True}
            return
        yield "tts_chunk", {"segment_id": i, "audio_b64": ""}
        time.sleep(0.02)
    yield "done", {"answer": f"answer to {context.question} (history={len(context.history)})", "cancelled": False}


def test_voice_ws_runs_turns_with_history(monkeypatch):
    script = {
        2: [AsrEvent("final", "câu một", 0, 0.0, 0.2, 5.0)],
        "finish": [AsrEvent("final", "câu hai", 1, 0.5, 0.6, 5.0)],
    }
    client = make_client(FakeEngine(script), monkeypatch, pipeline=fake_pipeline)
    with client.websocket_connect("/api/voice/ws") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "start", "sample_rate": 16000, "barge_in": False}))
        ws.send_bytes(pcm())
        ws.send_bytes(pcm())
        msgs = recv_until(ws, "turn_start")
        msgs += recv_until(ws, "done")  # turn 1 done
        ws.send_text(json.dumps({"type": "stop"}))
        rest = recv_until(ws, "turn_start")
        rest += recv_until(ws, "done")  # turn 2 done
        rest += recv_until(ws, "done")  # session done
    turn1_done = [m for m in msgs if m["type"] == "done"][0]
    turn2_done = [m for m in rest if m["type"] == "done" and m.get("turn_id") == 2][0]
    assert turn1_done["turn_id"] == 1 and "history=0" in turn1_done["answer"]
    assert "history=1" in turn2_done["answer"]  # turn 1 was added to history


def test_voice_ws_barge_in_cancels_turn(monkeypatch):
    script = {
        1: [AsrEvent("final", "hỏi gì đó", 0, 0.0, 0.1, 5.0)],
        3: [AsrEvent("partial", "khoan đã", 1, 0.2, 0.3, 5.0)],
    }
    client = make_client(FakeEngine(script), monkeypatch, pipeline=fake_pipeline)
    with client.websocket_connect("/api/voice/ws") as ws:
        ws.receive_text()
        ws.send_bytes(pcm())
        recv_until(ws, "tts_chunk")
        ws.send_bytes(pcm())
        ws.send_bytes(pcm())  # 3rd frame -> partial while the turn is playing
        msgs = recv_until(ws, "barge_in")
        msgs += recv_until(ws, "done")
    done = [m for m in msgs if m["type"] == "done"][-1]
    assert done["turn_id"] == 1 and done["cancelled"] is True
    n_chunks = sum(1 for m in msgs if m["type"] == "tts_chunk")
    assert n_chunks < 30


def slow_to_stop_pipeline(*, service, settings, context):
    """Like a TTS worker mid-segment: notices cancel only after ~1 s."""
    yield "tts_chunk", {"segment_id": 0, "audio_b64": ""}
    context.cancel.wait()
    time.sleep(1.0)
    yield "done", {"answer": "", "cancelled": True}


def test_barge_in_does_not_block_asr(monkeypatch):
    """While a cancelled turn winds down, the user's audio must keep being transcribed."""
    script = {
        1: [AsrEvent("final", "hỏi gì đó", 0, 0.0, 0.1, 5.0)],
        2: [AsrEvent("partial", "khoan", 1, 0.1, 0.2, 5.0)],
        3: [AsrEvent("partial", "khoan đã", 1, 0.1, 0.3, 5.0)],
    }
    client = make_client(FakeEngine(script), monkeypatch, pipeline=slow_to_stop_pipeline)
    with client.websocket_connect("/api/voice/ws") as ws:
        ws.receive_text()
        ws.send_bytes(pcm())
        recv_until(ws, "tts_chunk")
        t0 = time.perf_counter()
        ws.send_bytes(pcm())  # partial -> barge_in
        ws.send_bytes(pcm())  # second partial must not wait for the turn to stop
        msgs = recv_until(ws, "barge_in")
        msgs += [m for m in recv_until(ws, "partial") if m["type"] == "partial"]
        second_partial_s = time.perf_counter() - t0
        msgs += recv_until(ws, "done")
    assert second_partial_s < 0.5, f"ASR blocked for {second_partial_s:.2f}s behind the cancelled turn"
    assert sum(1 for m in msgs if m["type"] == "barge_in") == 1  # notified once
    assert [m for m in msgs if m["type"] == "done"][-1]["cancelled"] is True


def _turn_questions(script, monkeypatch, frames, start=None):
    client = make_client(FakeEngine(script), monkeypatch, pipeline=fake_pipeline)
    with client.websocket_connect("/api/voice/ws") as ws:
        ws.receive_text()
        if start:
            ws.send_text(json.dumps({"type": "start", "sample_rate": 16000, **start}))
        ws.send_bytes(pcm())
        recv_until(ws, "tts_chunk")  # turn 1 is answering
        for _ in range(frames - 1):
            ws.send_bytes(pcm())
        ws.send_text(json.dumps({"type": "stop"}))
        msgs = recv_until(ws, "turn_start")
        msgs += recv_until(ws, "done")
    return [m["question"] for m in msgs if m["type"] == "turn_start"]


def test_voice_ws_pause_mid_question_continues_question(monkeypatch):
    """A 0.6 s pause inside a question gives two finals; the second one must not be answered alone."""
    script = {
        1: [AsrEvent("final", "muốn nghỉ việc thì phải báo", 0, 0.0, 1.0, 5.0)],
        2: [AsrEvent("partial", "trước bao nhiêu", 1, 1.6, 2.0, 5.0)],
        3: [AsrEvent("final", "trước bao nhiêu ngày", 1, 1.6, 2.2, 5.0)],
    }
    assert _turn_questions(script, monkeypatch, 3) == ["muốn nghỉ việc thì phải báo trước bao nhiêu ngày"]


def test_voice_ws_new_question_after_long_gap_is_not_merged(monkeypatch):
    script = {
        1: [AsrEvent("final", "kết hôn được nghỉ mấy ngày", 0, 0.0, 1.0, 5.0)],
        2: [AsrEvent("partial", "tuổi nghỉ hưu", 1, 3.0, 3.5, 5.0)],
        3: [AsrEvent("final", "tuổi nghỉ hưu là bao nhiêu", 1, 3.0, 4.0, 5.0)],
    }
    assert _turn_questions(script, monkeypatch, 3) == ["tuổi nghỉ hưu là bao nhiêu"]
    # and the merge can be switched off
    script[3] = [AsrEvent("final", "trước bao nhiêu ngày", 1, 1.3, 2.0, 5.0)]
    assert _turn_questions(script, monkeypatch, 3, start={"continuation_gap_s": 0}) == ["trước bao nhiêu ngày"]
