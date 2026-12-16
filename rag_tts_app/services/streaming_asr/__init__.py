"""Streaming ASR: PCM frames in, partial/final transcripts out.

Two backends behind one session interface (``accept(samples)`` / ``finish()``):

- ``vad_offline``: Silero VAD + an *offline* transducer (our Vietnamese Zipformer).
  Partials come from re-decoding the in-progress utterance every N ms of audio;
  the final comes when VAD sees end of speech. Works with any offline model.
- ``online``: sherpa-onnx ``OnlineRecognizer`` with a *streaming* transducer
  (chunked attention + cached encoder state) and built-in endpoint rules.
"""

from rag_tts_app.services.streaming_asr.events import AsrEvent
from rag_tts_app.services.streaming_asr.sessions import OfflineVadSession, OnlineTransducerSession, StreamingAsrSession

__all__ = ["AsrEvent", "OfflineVadSession", "OnlineTransducerSession", "StreamingAsrSession"]
