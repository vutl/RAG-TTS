from __future__ import annotations

import base64
from io import BytesIO
import json
from typing import Any

import numpy as np
import soundfile as sf

from rag_tts_app.services.streaming_pipeline_models import PipecatRuntime


def load_pipecat_runtime() -> PipecatRuntime:
    from pipecat.clocks.system_clock import SystemClock
    from pipecat.frames.frames import EndFrame, Frame, StartFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.processors.frame_processor import (
        FrameDirection,
        FrameProcessor,
        FrameProcessorSetup,
    )
    from pipecat.utils.asyncio.task_manager import TaskManager, TaskManagerParams

    return PipecatRuntime(
        frame_cls=Frame,
        frame_direction=FrameDirection,
        frame_processor_cls=FrameProcessor,
        frame_processor_setup_cls=FrameProcessorSetup,
        pipeline_cls=Pipeline,
        start_frame_cls=StartFrame,
        end_frame_cls=EndFrame,
        task_manager_cls=TaskManager,
        task_manager_params_cls=TaskManagerParams,
        system_clock_cls=SystemClock,
    )


def sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def audio_to_wav_b64(audio: np.ndarray, *, sample_rate: int) -> str:
    bio = BytesIO()
    sf.write(bio, audio, sample_rate, format="WAV")
    return base64.b64encode(bio.getvalue()).decode("ascii")
