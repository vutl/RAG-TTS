"""Streaming ASR sessions with fake recognizers and the energy VAD (no models needed)."""

from __future__ import annotations

import numpy as np

from rag_tts_app.services.streaming_asr.sessions import OfflineVadSession, OnlineTransducerSession
from rag_tts_app.services.streaming_asr.vad import EnergyVad

SR = 16000


def tone(sec: float, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(sec * SR)) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(sec: float) -> np.ndarray:
    return np.zeros(int(sec * SR), dtype=np.float32)


def frames(audio: np.ndarray, ms: int = 100):
    n = SR * ms // 1000
    for i in range(0, len(audio), n):
        yield audio[i : i + n]


AUDIO = np.concatenate([silence(0.5), tone(1.5), silence(0.8), tone(0.9), silence(1.0)])


def test_energy_vad_finds_two_utterances_with_correct_timing():
    vad = EnergyVad(min_silence_s=0.5)
    segs = []
    for f in frames(AUDIO):
        segs += vad.accept(f)
    segs += vad.flush()
    assert len(segs) == 2
    assert abs(segs[0].start_s - 0.5) < 0.25 and abs(segs[0].end_s - 2.0) < 0.1
    assert abs(segs[1].start_s - 2.8) < 0.25 and abs(segs[1].end_s - 3.7) < 0.1


def fake_transcribe(samples: np.ndarray) -> str:
    return f"{len(samples) / SR:.1f}s"


def test_offline_vad_session_partials_then_final_per_utterance():
    sess = OfflineVadSession(fake_transcribe, EnergyVad(min_silence_s=0.5), partial_interval_s=0.5)
    events = []
    for f in frames(AUDIO):
        events += sess.accept(f)
    events += sess.finish()
    finals = [e for e in events if e.type == "final"]
    partials = [e for e in events if e.type == "partial"]
    assert [e.segment_id for e in finals] == [0, 1]
    assert partials and partials[0].segment_id == 0
    # every partial of utterance 0 comes before its final
    first_final_idx = events.index(finals[0])
    assert all(events.index(p) < first_final_idx for p in partials if p.segment_id == 0)
    # finals decode the whole utterance (≈1.5 s + preroll), partials only what has arrived so far
    assert float(finals[0].text[:-1]) >= 1.5


def test_offline_vad_session_drops_empty_finals():
    sess = OfflineVadSession(lambda s: "", EnergyVad(min_silence_s=0.5))
    events = []
    for f in frames(AUDIO):
        events += sess.accept(f)
    assert events == []


class FakeOnlineRecognizer:
    """Mimics sherpa_onnx.OnlineRecognizer: text grows with voiced audio,
    endpoint after 0.6 s of trailing silence following some text."""

    class Stream:
        def __init__(self):
            self.voiced = 0
            self.trailing = 0
            self.pending = np.zeros(0, dtype=np.float32)
            self.finished = False

        def accept_waveform(self, sr, samples):
            self.pending = np.concatenate([self.pending, samples])

        def input_finished(self):
            self.finished = True

    def create_stream(self):
        return self.Stream()

    def is_ready(self, s):
        return len(s.pending) >= 1600

    def decode_stream(self, s):
        chunk, s.pending = s.pending[:1600], s.pending[1600:]
        if np.abs(chunk).max() > 0.01:
            s.voiced += 1
            s.trailing = 0
        else:
            s.trailing += 1

    def get_result(self, s):
        return "x" * s.voiced

    def is_endpoint(self, s):
        return s.voiced > 0 and s.trailing >= 6

    def reset(self, s):
        s.voiced = s.trailing = 0


def test_online_session_endpointing_and_reset():
    sess = OnlineTransducerSession(FakeOnlineRecognizer())
    events = []
    for f in frames(AUDIO):
        events += sess.accept(f)
    events += sess.finish()
    finals = [e for e in events if e.type == "final"]
    assert [len(e.text) for e in finals] == [15, 9]
    assert [e.segment_id for e in finals] == [0, 1]
    assert finals[1].start_s > finals[0].end_s - 0.01
    assert any(e.type == "partial" for e in events)
