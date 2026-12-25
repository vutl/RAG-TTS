"""Voice activity detection for streaming ASR.

Interface (duck-typed):
    accept(samples) -> list[SpeechSegment]   completed utterances
    in_speech -> bool                        is an utterance in progress?
    current() -> SpeechSegment | None        the in-progress utterance so far
    flush() -> list[SpeechSegment]           close any open utterance (end of stream)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class SpeechSegment:
    start_s: float
    samples: np.ndarray  # float32, 16 kHz

    @property
    def end_s(self) -> float:
        return self.start_s + len(self.samples) / 16000.0


class SileroVad:
    """sherpa-onnx Silero VAD. The model consumes fixed windows (512 samples at
    16 kHz), so incoming frames of any size are buffered into windows.

    An utterance ends after ``min_silence_s`` of non-speech: that hangover is the
    main latency cost of VAD endpointing (too short splits sentences at pauses,
    too long makes the user wait).

    Silero marks speech start late on soft onsets, so ``preroll_s`` of audio before
    each segment is prepended (never reaching back into the previous segment), as
    ``EnergyVad`` already does. Measured with Zipformer on FLEURS vi (857 utts): the
    first word was lost in 51 utterances without pre-roll, 9 with 0.3 s.
    """

    def __init__(
        self,
        model_path: str,
        *,
        threshold: float = 0.5,
        min_silence_s: float = 0.5,
        min_speech_s: float = 0.25,
        max_speech_s: float = 20.0,
        preroll_s: float = 0.3,
        sample_rate: int = 16000,
    ) -> None:
        import sherpa_onnx

        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = model_path
        cfg.silero_vad.threshold = threshold
        cfg.silero_vad.min_silence_duration = min_silence_s
        cfg.silero_vad.min_speech_duration = min_speech_s
        cfg.silero_vad.max_speech_duration = max_speech_s
        cfg.sample_rate = sample_rate
        self._sr = sample_rate
        self._window = cfg.silero_vad.window_size
        self._vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=max(30.0, max_speech_s + 5))
        self._pending = np.zeros(0, dtype=np.float32)
        self._preroll_n = int(preroll_s * sample_rate)
        self._hist = np.zeros(0, dtype=np.float32)  # most recent audio given to the model
        self._hist_end = 0                           # sample index just after _hist
        self._hist_max = int((max_speech_s + min_silence_s + preroll_s + 10.0) * sample_rate)
        self._last_end = 0                           # end (sample index) of the last emitted segment

    def _remember(self, samples: np.ndarray) -> None:
        self._hist = np.concatenate([self._hist, samples])[-self._hist_max :]
        self._hist_end += len(samples)

    def _with_preroll(self, start: int, samples: np.ndarray) -> SpeechSegment:
        hist_start = self._hist_end - len(self._hist)
        lo = max(start - self._preroll_n, self._last_end, hist_start, 0)
        if lo < start <= self._hist_end:
            samples = np.concatenate([self._hist[lo - hist_start : start - hist_start], samples])
            start = lo
        return SpeechSegment(start / self._sr, samples)

    def accept(self, samples: np.ndarray) -> list[SpeechSegment]:
        buf = np.concatenate([self._pending, samples.astype(np.float32, copy=False)])
        n = (len(buf) // self._window) * self._window
        self._remember(buf[:n])
        for i in range(0, n, self._window):
            self._vad.accept_waveform(buf[i : i + self._window])
        self._pending = buf[n:]
        return self._drain()

    @property
    def in_speech(self) -> bool:
        return bool(self._vad.is_speech_detected())

    def current(self) -> SpeechSegment | None:
        if not self.in_speech:
            return None
        seg = self._vad.current_segment
        return self._with_preroll(seg.start, np.asarray(seg.samples, dtype=np.float32))

    def flush(self) -> list[SpeechSegment]:
        if len(self._pending):
            pad = np.zeros(self._window - len(self._pending), dtype=np.float32)
            last = np.concatenate([self._pending, pad])
            self._remember(last)
            self._vad.accept_waveform(last)
            self._pending = np.zeros(0, dtype=np.float32)
        self._vad.flush()
        return self._drain()

    def _drain(self) -> list[SpeechSegment]:
        out = []
        while not self._vad.empty():
            seg = self._vad.front
            samples = np.asarray(seg.samples, dtype=np.float32)
            out.append(self._with_preroll(seg.start, samples))
            self._last_end = seg.start + len(samples)
            self._vad.pop()
        return out


class EnergyVad:
    """Dependency-free RMS-energy VAD. Used as a fallback when the Silero model
    is unavailable, and in tests. Much worse than Silero in noise: it detects
    *energy*, not *speech*."""

    def __init__(
        self,
        *,
        threshold_db: float = -40.0,
        frame_ms: int = 30,
        min_speech_s: float = 0.15,
        min_silence_s: float = 0.5,
        preroll_s: float = 0.2,
        max_speech_s: float = 20.0,
        sample_rate: int = 16000,
    ) -> None:
        self._sr = sample_rate
        self._frame = int(sample_rate * frame_ms / 1000)
        self._thr = threshold_db
        self._min_speech = max(1, round(min_speech_s * 1000 / frame_ms))
        self._min_silence = max(1, round(min_silence_s * 1000 / frame_ms))
        self._max_frames = round(max_speech_s * 1000 / frame_ms)
        self._preroll: deque[np.ndarray] = deque(maxlen=max(1, round(preroll_s * 1000 / frame_ms)))
        self._pending = np.zeros(0, dtype=np.float32)
        self._frame_idx = 0          # frames consumed so far
        self._voiced_run = 0
        self._silence_run = 0
        self._candidate: list[np.ndarray] = []
        self._seg: list[np.ndarray] | None = None
        self._seg_start_frame = 0

    def _is_voiced(self, frame: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)) + 1e-12)
        return 20 * np.log10(rms) > self._thr

    def accept(self, samples: np.ndarray) -> list[SpeechSegment]:
        out: list[SpeechSegment] = []
        buf = np.concatenate([self._pending, samples.astype(np.float32, copy=False)])
        n = (len(buf) // self._frame) * self._frame
        for i in range(0, n, self._frame):
            seg = self._step(buf[i : i + self._frame])
            if seg is not None:
                out.append(seg)
        self._pending = buf[n:]
        return out

    def _step(self, frame: np.ndarray) -> SpeechSegment | None:
        voiced = self._is_voiced(frame)
        done = None
        if self._seg is None:
            if voiced:
                self._voiced_run += 1
                self._candidate.append(frame)
                if self._voiced_run >= self._min_speech:
                    pre = list(self._preroll)
                    self._seg = pre + self._candidate
                    self._seg_start_frame = self._frame_idx + 1 - len(self._candidate) - len(pre)
                    self._silence_run = 0
                    self._candidate = []
            else:
                self._preroll.extend(self._candidate)
                self._preroll.append(frame)
                self._candidate, self._voiced_run = [], 0
        else:
            self._seg.append(frame)
            self._silence_run = 0 if voiced else self._silence_run + 1
            if self._silence_run >= self._min_silence or len(self._seg) >= self._max_frames:
                keep = len(self._seg) - self._silence_run  # drop trailing silence
                done = self._close(keep)
        self._frame_idx += 1
        return done

    def _close(self, keep: int) -> SpeechSegment:
        assert self._seg is not None
        seg = SpeechSegment(self._seg_start_frame * self._frame / self._sr, np.concatenate(self._seg[:keep]))
        self._seg, self._voiced_run, self._silence_run = None, 0, 0
        self._preroll.clear()
        return seg

    @property
    def in_speech(self) -> bool:
        return self._seg is not None

    def current(self) -> SpeechSegment | None:
        if self._seg is None:
            return None
        return SpeechSegment(self._seg_start_frame * self._frame / self._sr, np.concatenate(self._seg))

    def flush(self) -> list[SpeechSegment]:
        if self._seg is None:
            return []
        return [self._close(len(self._seg) - self._silence_run)]
