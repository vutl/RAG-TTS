"""SileroVad pre-roll, tested with a fake sherpa-onnx detector (no model needed)."""
from types import SimpleNamespace

import numpy as np

from rag_tts_app.services.streaming_asr.vad import SileroVad

SR = 16000


class _FakeDetector:
    """Emits fixed segments (start, end in samples) once all their audio has been seen."""

    def __init__(self, segments):
        self.todo, self.fed, self.audio, self.ready = list(segments), 0, [], []

    def accept_waveform(self, w):
        self.audio.append(np.asarray(w, dtype=np.float32)); self.fed += len(w)
        while self.todo and self.todo[0][1] <= self.fed:
            a, b = self.todo.pop(0)
            x = np.concatenate(self.audio)
            self.ready.append(SimpleNamespace(start=a, samples=x[a:b]))

    def flush(self):
        pass

    def empty(self):
        return not self.ready

    @property
    def front(self):
        return self.ready[0]

    def pop(self):
        self.ready.pop(0)

    def is_speech_detected(self):
        return False


def _vad(segments, preroll_s=0.3):
    v = SileroVad.__new__(SileroVad)
    v._sr, v._window, v._vad = SR, 512, _FakeDetector(segments)
    v._pending = np.zeros(0, dtype=np.float32)
    v._preroll_n = int(preroll_s * SR)
    v._hist, v._hist_end, v._hist_max, v._last_end = np.zeros(0, dtype=np.float32), 0, 40 * SR, 0
    return v


def _run(v, x):
    segs = []
    for i in range(0, len(x), 1600):
        segs += v.accept(x[i : i + 1600])
    return segs + v.flush()


def test_segment_gets_preroll_from_the_audio_before_it():
    x = np.arange(4 * SR, dtype=np.float32) / SR  # sample value = time in s
    segs = _run(_vad([(int(1.0 * SR), int(2.0 * SR))]), x)
    assert len(segs) == 1
    assert abs(segs[0].start_s - 0.7) < 1e-6
    assert np.array_equal(segs[0].samples, x[int(0.7 * SR) : int(2.0 * SR)])


def test_preroll_never_reaches_into_the_previous_segment():
    x = np.arange(5 * SR, dtype=np.float32) / SR
    segs = _run(_vad([(int(1.0 * SR), int(2.0 * SR)), (int(2.1 * SR), int(3.0 * SR))]), x)
    assert abs(segs[1].start_s - 2.0) < 1e-6  # 0.1 s gap: only 0.1 s of pre-roll available
    assert np.array_equal(np.concatenate([s.samples for s in segs]), x[int(0.7 * SR) : int(3.0 * SR)])


def test_preroll_at_stream_start_is_clamped():
    x = np.ones(2 * SR, dtype=np.float32)
    segs = _run(_vad([(int(0.1 * SR), int(1.0 * SR))]), x)
    assert segs[0].start_s == 0.0 and len(segs[0].samples) == SR
