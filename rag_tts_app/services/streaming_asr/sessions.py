from __future__ import annotations

import time
from typing import Any, Callable, Protocol

import numpy as np

from rag_tts_app.services.streaming_asr.events import AsrEvent

SAMPLE_RATE = 16000


class StreamingAsrSession(Protocol):
    def accept(self, samples: np.ndarray) -> list[AsrEvent]: ...
    def finish(self) -> list[AsrEvent]: ...


class OfflineVadSession:
    """Pseudo-streaming on top of an offline model.

    - final:   when the VAD closes an utterance, decode the whole utterance once.
    - partial: while an utterance is open, re-decode it every ``partial_interval_s``
               of *new audio* (audio clock, not wall clock: deterministic and it
               naturally slows down if the server falls behind).

    Cost: every partial re-decodes the utterance from its start, so compute grows
    quadratically with utterance length. ``partial_max_window_s`` caps that by
    decoding only the most recent window for partials (finals always use the full
    utterance). A true streaming model avoids this entirely.
    """

    def __init__(
        self,
        transcribe: Callable[[np.ndarray], str],
        vad: Any,
        *,
        partial_interval_s: float = 0.6,
        partial_max_window_s: float = 10.0,
    ) -> None:
        self._transcribe = transcribe
        self._vad = vad
        self._partial_every = int(partial_interval_s * SAMPLE_RATE)
        self._partial_window = int(partial_max_window_s * SAMPLE_RATE)
        self._since_partial = 0
        self._last_partial = ""
        self._segment_id = 0

    def _decode(self, samples: np.ndarray) -> tuple[str, float]:
        t0 = time.perf_counter()
        text = self._transcribe(samples).strip()
        return text, (time.perf_counter() - t0) * 1000.0

    def accept(self, samples: np.ndarray) -> list[AsrEvent]:
        events = [self._final(seg) for seg in self._vad.accept(samples)]
        events = [e for e in events if e is not None]

        if self._vad.in_speech:
            self._since_partial += len(samples)
            if self._since_partial >= self._partial_every:
                self._since_partial = 0
                cur = self._vad.current()
                if cur is not None and len(cur.samples):
                    text, ms = self._decode(cur.samples[-self._partial_window :])
                    if text and text != self._last_partial:
                        self._last_partial = text
                        events.append(AsrEvent("partial", text, self._segment_id, cur.start_s, cur.end_s, ms))
        else:
            self._since_partial = 0
        return events

    def finish(self) -> list[AsrEvent]:
        return [e for e in (self._final(seg) for seg in self._vad.flush()) if e is not None]

    def _final(self, seg) -> AsrEvent | None:
        text, ms = self._decode(seg.samples)
        self._last_partial = ""
        self._since_partial = 0
        if not text:  # VAD fired on noise / breath: nothing to say
            return None
        ev = AsrEvent("final", text, self._segment_id, seg.start_s, seg.end_s, ms)
        self._segment_id += 1
        return ev


class OnlineTransducerSession:
    """True streaming with a sherpa-onnx ``OnlineRecognizer`` (streaming transducer).

    The encoder processes fixed chunks with cached left context, so each new chunk
    costs the same: no re-decoding. Endpointing uses sherpa's rules:
      rule1: trailing silence ≥ rule1 s with nothing decoded (reset idle stream)
      rule2: trailing silence ≥ rule2 s after some text  → end of utterance
      rule3: utterance longer than rule3 s               → force a cut
    """

    def __init__(self, recognizer: Any) -> None:
        self._rec = recognizer
        self._stream = recognizer.create_stream()
        self._samples_in = 0
        self._seg_start = 0
        self._segment_id = 0
        self._last = ""

    def accept(self, samples: np.ndarray) -> list[AsrEvent]:
        self._stream.accept_waveform(SAMPLE_RATE, samples.astype(np.float32, copy=False))
        self._samples_in += len(samples)
        return self._decode_ready()

    def _decode_ready(self, *, force_final: bool = False) -> list[AsrEvent]:
        t0 = time.perf_counter()
        while self._rec.is_ready(self._stream):
            self._rec.decode_stream(self._stream)
        text = str(self._rec.get_result(self._stream)).strip()
        ms = (time.perf_counter() - t0) * 1000.0
        start_s, end_s = self._seg_start / SAMPLE_RATE, self._samples_in / SAMPLE_RATE

        events: list[AsrEvent] = []
        if force_final or self._rec.is_endpoint(self._stream):
            if text:
                events.append(AsrEvent("final", text, self._segment_id, start_s, end_s, ms))
                self._segment_id += 1
            self._rec.reset(self._stream)
            self._seg_start = self._samples_in
            self._last = ""
        elif text and text != self._last:
            self._last = text
            events.append(AsrEvent("partial", text, self._segment_id, start_s, end_s, ms))
        return events

    def finish(self) -> list[AsrEvent]:
        # Tail padding flushes the encoder's right context, then mark input done.
        self._stream.accept_waveform(SAMPLE_RATE, np.zeros(int(0.66 * SAMPLE_RATE), dtype=np.float32))
        self._stream.input_finished()
        return self._decode_ready(force_final=True)
