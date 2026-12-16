from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class AsrEvent:
    type: str            # "partial" | "final"
    text: str
    segment_id: int      # utterance index within the session
    start_s: float       # audio time (seconds since session start)
    end_s: float         # audio time of the last sample covered by this result
    decode_ms: float     # compute time spent producing this result

    def to_dict(self) -> dict:
        return asdict(self)
