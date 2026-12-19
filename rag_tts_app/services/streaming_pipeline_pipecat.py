from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
import threading
import time
from typing import Any, Callable

import requests
from fastapi.responses import StreamingResponse

from rag_tts_app.core.settings import Settings
from rag_tts_app.services.rag_stream_client import RagStreamClient
from rag_tts_app.services.rag_tts_service import RagTtsService
from rag_tts_app.services.streaming_pipeline_common import (
    audio_to_wav_b64,
    load_pipecat_runtime,
    sse,
)
from rag_tts_app.services.streaming_pipeline_models import StreamContext
from rag_tts_app.services.streaming_text_aggregator import StreamingTextAggregator


logger = logging.getLogger(__name__)


def start_pipecat_streaming_pipeline(
    *,
    service: RagTtsService,
    settings: Settings,
    context: StreamContext,
) -> StreamingResponse:
    runtime_imports = load_pipecat_runtime()
    Frame = runtime_imports.frame_cls
    FrameDirection = runtime_imports.frame_direction
    FrameProcessor = runtime_imports.frame_processor_cls
    FrameProcessorSetup = runtime_imports.frame_processor_setup_cls
    Pipeline = runtime_imports.pipeline_cls
    StartFrame = runtime_imports.start_frame_cls
    EndFrame = runtime_imports.end_frame_cls
    TaskManager = runtime_imports.task_manager_cls
    TaskManagerParams = runtime_imports.task_manager_params_cls
    SystemClock = runtime_imports.system_clock_cls

    @dataclass
    class RagDeltaFrame(Frame):
        delta: str
        answer_so_far: str

    @dataclass
    class RagSegmentFrame(Frame):
        segment_id: int
        text: str

    @dataclass
    class TTSChunkFrame(Frame):
        segment_id: int
        chunk_index: int
        audio_b64: str
        sample_rate: int
        voice_id: str
        audio_samples: int
        audio_duration: float | None
        synth_method: str

    @dataclass
    class TTSSegmentDoneFrame(Frame):
        segment_id: int
        duration_ms: float
        emitted_chunks: int

    @dataclass
    class PipecatDoneFrame(Frame):
        pass

    @dataclass
    class ErrorEventFrame(Frame):
        stage: str
        message: str
        segment_id: int | None = None

    class RagAggregatorProcessor(FrameProcessor):
        def __init__(self) -> None:
            super().__init__()
            self._next_segment_id = 0
            self._aggregator = StreamingTextAggregator(
                min_chars=settings.stream_segment_min_chars,
                max_chars=settings.stream_segment_max_chars,
                idle_ms=settings.stream_segment_idle_ms,
            )

        async def process_frame(self, frame: Any, direction: Any) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, RagDeltaFrame):
                await self.push_frame(frame, direction)
                for seg_text in self._aggregator.flush_if_idle():
                    await self._push_segment(seg_text)
                for seg_text in self._aggregator.add_delta(frame.delta):
                    await self._push_segment(seg_text)
            elif isinstance(frame, EndFrame):
                for seg_text in self._aggregator.flush_all():
                    await self._push_segment(seg_text)
                await self.push_frame(PipecatDoneFrame(), direction)
                await self.push_frame(frame, direction)
            else:
                await self.push_frame(frame, direction)

        async def _push_segment(self, text: str) -> None:
            clean = service.speech_text(text.strip())  # Markdown-free, lexicon applied
            if not clean:
                return
            segment_id = self._next_segment_id
            self._next_segment_id += 1
            await self.push_frame(RagSegmentFrame(segment_id=segment_id, text=clean))

    class VieneuTTSProcessor(FrameProcessor):
        def __init__(self) -> None:
            super().__init__()
            self._selected_voice_id: str | None = None
            self._voice_data: Any = None

        async def process_frame(self, frame: Any, direction: Any) -> None:
            await super().process_frame(frame, direction)
            if not isinstance(frame, RagSegmentFrame):
                await self.push_frame(frame, direction)
                return

            await self.push_frame(frame, direction)
            seg_t0 = time.perf_counter()
            emitted_chunks = 0
            try:
                runtime = service.initialize()
                if self._voice_data is None:
                    self._selected_voice_id, self._voice_data = service._choose_voice(
                        runtime, context.voice_id
                    )

                audio_full = runtime.tts.infer(
                    text=frame.text,
                    voice=self._voice_data,
                    max_chars=context.max_chars,
                    temperature=context.temperature,
                )
                emitted_chunks = 1
                sample_rate = runtime.tts.sample_rate
                audio_samples = int(len(audio_full))
                await self.push_frame(
                    TTSChunkFrame(
                        segment_id=frame.segment_id,
                        chunk_index=0,
                        sample_rate=sample_rate,
                        audio_samples=audio_samples,
                        audio_duration=audio_samples / sample_rate if sample_rate else None,
                        audio_b64=audio_to_wav_b64(
                            audio_full, sample_rate=sample_rate
                        ),
                        voice_id=self._selected_voice_id or "",
                        synth_method="infer_segment",
                    )
                )

                await self.push_frame(
                    TTSSegmentDoneFrame(
                        segment_id=frame.segment_id,
                        duration_ms=(time.perf_counter() - seg_t0) * 1000.0,
                        emitted_chunks=emitted_chunks,
                    )
                )
            except Exception as exc:
                await self.push_frame(
                    ErrorEventFrame(
                        stage="tts",
                        message=str(exc),
                        segment_id=frame.segment_id,
                    )
                )

    class SSECollectorProcessor(FrameProcessor):
        def __init__(self, event_q: asyncio.Queue[tuple[str, dict[str, Any]]]) -> None:
            super().__init__()
            self._event_q = event_q

        async def process_frame(self, frame: Any, direction: Any) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, RagDeltaFrame):
                await self._event_q.put(
                    (
                        "rag_delta",
                        {
                            "delta": frame.delta,
                            "answer_so_far": frame.answer_so_far,
                            "pipecat_frame": frame.name,
                        },
                    )
                )
            elif isinstance(frame, RagSegmentFrame):
                await self._event_q.put(
                    (
                        "rag_segment",
                        {
                            "segment_id": frame.segment_id,
                            "text": frame.text,
                            "pipecat_frame": frame.name,
                        },
                    )
                )
            elif isinstance(frame, TTSChunkFrame):
                await self._event_q.put(
                    (
                        "tts_chunk",
                        {
                            "segment_id": frame.segment_id,
                            "chunk_index": frame.chunk_index,
                            "sample_rate": frame.sample_rate,
                            "audio_samples": frame.audio_samples,
                            "audio_duration": frame.audio_duration,
                            "audio_b64": frame.audio_b64,
                            "voice_id": frame.voice_id,
                            "synth_method": frame.synth_method,
                            "pipecat_frame": frame.name,
                        },
                    )
                )
            elif isinstance(frame, TTSSegmentDoneFrame):
                await self._event_q.put(
                    (
                        "tts_segment_done",
                        {
                            "segment_id": frame.segment_id,
                            "duration_ms": frame.duration_ms,
                            "emitted_chunks": frame.emitted_chunks,
                            "pipecat_frame": frame.name,
                        },
                    )
                )
            elif isinstance(frame, ErrorEventFrame):
                payload: dict[str, Any] = {"stage": frame.stage, "message": frame.message}
                if frame.segment_id is not None:
                    payload["segment_id"] = frame.segment_id
                await self._event_q.put(("error", payload))
            elif isinstance(frame, PipecatDoneFrame):
                await self._event_q.put(("pipecat_done", {"pipecat_frame": frame.name}))

    async def event_stream():
        total_t0 = time.perf_counter()
        first_audio_ms: float | None = None
        rag_first_delta_ms: float | None = None
        first_segment_ms: float | None = None
        rag_done_ms: float | None = None
        tts_done_ms: float | None = None
        answer_so_far = ""
        counters = {
            "segments_enqueued": 0,
            "tts_chunks_emitted": 0,
            "tts_segments_done": 0,
            "errors": 0,
        }
        event_q: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        task_manager = TaskManager()
        task_manager.setup(TaskManagerParams(loop=loop))
        clock = SystemClock()
        clock.start()
        pipeline = Pipeline(
            [
                RagAggregatorProcessor(),
                VieneuTTSProcessor(),
                SSECollectorProcessor(event_q),
            ]
        )
        await pipeline.setup(FrameProcessorSetup(clock=clock, task_manager=task_manager))
        await pipeline.queue_frame(StartFrame(audio_out_sample_rate=24000))

        rag_done = threading.Event()
        pipeline_done = False

        def submit(coro: Any) -> None:
            asyncio.run_coroutine_threadsafe(coro, loop).result()

        def emit_timing(step: str, ms: float | None) -> None:
            if ms is None:
                return
            submit(event_q.put(("timing", {"step": step, "ms": ms})))
            logger.info(
                "pipecat_stream_timing step=%s ms=%.2f question_len=%d",
                step,
                ms,
                len(context.question),
            )

        def rag_worker() -> None:
            nonlocal answer_so_far, rag_done_ms
            client = RagStreamClient(settings.rag_url, read_timeout=settings.rag_stream_read_timeout)
            try:
                for delta in client.iter_deltas(
                    question=context.question,
                    workspace_id=context.workspace_id,
                    document_ids=context.document_ids,
                    system_prompt_id=context.system_prompt_id,
                    history=context.history,
                    timeout=context.timeout,
                ):
                    answer_so_far += delta
                    submit(
                        pipeline.queue_frame(
                            RagDeltaFrame(delta=delta, answer_so_far=answer_so_far),
                            FrameDirection.DOWNSTREAM,
                        )
                    )
            except requests.RequestException as exc:
                submit(event_q.put(("error", {"stage": "rag", "message": str(exc)})))
            except Exception as exc:
                submit(event_q.put(("error", {"stage": "rag", "message": str(exc)})))
            finally:
                submit(pipeline.queue_frame(EndFrame(), FrameDirection.DOWNSTREAM))
                rag_done_ms = (time.perf_counter() - total_t0) * 1000.0
                emit_timing("rag_done", rag_done_ms)
                rag_done.set()

        thread = threading.Thread(target=rag_worker, daemon=True)
        thread.start()

        try:
            while True:
                event_name, data = await event_q.get()
                if event_name == "error":
                    counters["errors"] += 1
                if event_name == "rag_delta" and rag_first_delta_ms is None:
                    rag_first_delta_ms = (time.perf_counter() - total_t0) * 1000.0
                    await event_q.put(("timing", {"step": "rag_first_delta", "ms": rag_first_delta_ms}))
                if event_name == "rag_segment":
                    counters["segments_enqueued"] += 1
                    if first_segment_ms is None:
                        first_segment_ms = (time.perf_counter() - total_t0) * 1000.0
                        await event_q.put(("timing", {"step": "first_segment", "ms": first_segment_ms}))
                if event_name == "tts_chunk":
                    counters["tts_chunks_emitted"] += 1
                if event_name == "tts_chunk" and first_audio_ms is None:
                    first_audio_ms = (time.perf_counter() - total_t0) * 1000.0
                    await event_q.put(("timing", {"step": "first_tts_chunk", "ms": first_audio_ms}))
                if event_name == "tts_segment_done":
                    counters["tts_segments_done"] += 1
                if event_name == "pipecat_done":
                    tts_done_ms = (time.perf_counter() - total_t0) * 1000.0
                    await event_q.put(("timing", {"step": "tts_done", "ms": tts_done_ms}))
                    pipeline_done = True
                    yield sse(event_name, data)
                    break
                yield sse(event_name, data)

            while not rag_done.is_set():
                await asyncio.sleep(0.01)
        finally:
            await pipeline.cleanup()

        total_ms = (time.perf_counter() - total_t0) * 1000.0
        lag_rag_to_audio_ms: float | None = None
        if rag_first_delta_ms is not None and first_audio_ms is not None:
            lag_rag_to_audio_ms = max(0.0, first_audio_ms - rag_first_delta_ms)
        logger.info(
            "pipecat_stream_summary total_ms=%.2f rag_first_delta_ms=%s first_segment_ms=%s first_audio_ms=%s rag_done_ms=%s tts_done_ms=%s segments=%d tts_chunks=%d tts_segments=%d errors=%d",
            total_ms,
            f"{rag_first_delta_ms:.2f}" if rag_first_delta_ms is not None else "none",
            f"{first_segment_ms:.2f}" if first_segment_ms is not None else "none",
            f"{first_audio_ms:.2f}" if first_audio_ms is not None else "none",
            f"{rag_done_ms:.2f}" if rag_done_ms is not None else "none",
            f"{tts_done_ms:.2f}" if tts_done_ms is not None else "none",
            counters["segments_enqueued"],
            counters["tts_chunks_emitted"],
            counters["tts_segments_done"],
            counters["errors"],
        )

        yield sse(
            "done",
            {
                "question": context.question,
                "answer": answer_so_far,
                "timings": {
                    "total": total_ms / 1000.0,
                    "total_ms": total_ms,
                    "first_audio_ms": first_audio_ms,
                    "rag_first_delta_ms": rag_first_delta_ms,
                    "first_segment_ms": first_segment_ms,
                    "rag_done_ms": rag_done_ms,
                    "tts_done_ms": tts_done_ms,
                    "rag_to_first_audio_ms": lag_rag_to_audio_ms,
                },
                "counters": {
                    "segments_enqueued": counters["segments_enqueued"],
                    "tts_chunks_emitted": counters["tts_chunks_emitted"],
                    "tts_segments_done": counters["tts_segments_done"],
                    "errors": counters["errors"],
                },
                "pipecat_runtime": True,
                "pipecat_pipeline_done": pipeline_done,
            },
        )

    return StreamingResponse(event_stream(), media_type="text/event-stream")
