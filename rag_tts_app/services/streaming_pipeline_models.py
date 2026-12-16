from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any


@dataclass
class Segment:
    segment_id: int
    text: str


@dataclass
class StreamContext:
    question: str
    workspace_id: str
    document_ids: list[str]
    system_prompt_id: str
    history: list[list[str]]
    voice_id: str | None
    max_chars: int
    temperature: float
    timeout: int
    tts_workers: int = 1
    # perf_counter() when the HTTP request arrived; enables end-to-end (e2e_*) timings.
    request_t0: float | None = None
    # Set by the caller to abort the turn (barge-in / client disconnect).
    cancel: threading.Event | None = None


@dataclass
class PipecatRuntime:
    frame_cls: type
    frame_direction: Any
    frame_processor_cls: type
    frame_processor_setup_cls: type
    pipeline_cls: type
    start_frame_cls: type
    end_frame_cls: type
    task_manager_cls: type
    task_manager_params_cls: type
    system_clock_cls: type
