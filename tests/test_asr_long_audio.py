import numpy as np

from rag_tts_app.services.asr_zipformer_service import MAX_DECODE_S, ZipformerAsrService, split_long_audio

SR = 16000


def _speech_like(seconds: float, gaps_at=()) -> np.ndarray:
    """Noise 'speech' with 0.3 s silent gaps starting at the given times."""
    x = (0.1 * np.random.default_rng(0).standard_normal(int(seconds * SR))).astype(np.float32)
    for g in gaps_at:
        x[int(g * SR) : int((g + 0.3) * SR)] = 0.0
    return x


def test_short_audio_is_one_piece():
    x = _speech_like(12.0)
    pieces = split_long_audio(x, SR)
    assert len(pieces) == 1 and np.array_equal(pieces[0], x)


def test_long_audio_is_cut_in_the_pauses_and_nothing_is_lost():
    x = _speech_like(75.0, gaps_at=(27.0, 54.5))
    pieces = split_long_audio(x, SR)
    assert all(len(p) <= MAX_DECODE_S * SR for p in pieces)
    assert sum(len(p) for p in pieces) == len(x)
    assert np.array_equal(np.concatenate(pieces), x)
    cuts = np.cumsum([len(p) for p in pieces])[:-1] / SR
    assert len(cuts) == 2
    assert 27.0 <= cuts[0] <= 27.3 and 54.5 <= cuts[1] <= 54.8


class _Result:
    def __init__(self, text):
        self.text = text


class _Stream:
    def __init__(self, log):
        self.log, self.result = log, None

    def accept_waveform(self, sr, samples):
        self.log.append(len(samples) / sr)
        self.result = _Result(f"P{len(self.log)}")


class _Recognizer:
    def __init__(self):
        self.log = []

    def create_stream(self):
        return _Stream(self.log)

    def decode_stream(self, stream):
        pass


def test_service_decodes_long_audio_in_pieces(tmp_path):
    svc = ZipformerAsrService(repo_id="x", local_dir=tmp_path)
    svc._recognizer = _Recognizer()
    text = svc.transcribe_samples(_speech_like(70.0, gaps_at=(28.0, 56.0)))
    assert svc._recognizer.log and max(svc._recognizer.log) <= MAX_DECODE_S
    assert abs(sum(svc._recognizer.log) - 70.0) < 1e-6
    assert text == "p1 p2 p3"


def test_service_short_audio_is_a_single_decode(tmp_path):
    svc = ZipformerAsrService(repo_id="x", local_dir=tmp_path)
    svc._recognizer = _Recognizer()
    assert svc.transcribe_samples(_speech_like(5.0)) == "p1"
    assert svc._recognizer.log == [5.0]
