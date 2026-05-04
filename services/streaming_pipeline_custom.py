from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any

import requests
from fastapi.responses import StreamingResponse

from rag_tts_app.core.settings import Settings
from rag_tts_app.services.rag_stream_client import RagStreamClient
from rag_tts_app.services.rag_tts_service import RagTtsService
from rag_tts_app.services.streaming_pipeline_common import audio_to_wav_b64, sse
from rag_tts_app.services.streaming_pipeline_models import Segment, StreamContext
from rag_tts_app.services.streaming_text_aggregator import StreamingTextAggregator


logger = logging.getLogger(__name__)


def start_streaming_pipeline(
    *,
    service: RagTtsService,
    settings: Settings,
    context: StreamContext,
) -> StreamingResponse:
    def event_stream():
        total_t0 = time.perf_counter()
        answer_so_far = ""
        first_audio_ms: float | None = None
        rag_first_delta_ms: float | None = None
        rag_done_ms: float | None = None
        first_segment_ms: float | None = None
        tts_done_ms: float | None = None
        counters = {
            "segment_id": 0,
            "segments_enqueued": 0,
            "tts_chunks_emitted": 0,
            "tts_segments_done": 0,
            "errors": 0,
        }
        counters_lock = threading.Lock()

        worker_count = max(1, min(int(context.tts_workers or 1), 4))
        segment_q: queue.Queue[Segment | None] = queue.Queue(maxsize=16)
        tts_result_q: queue.Queue[tuple[int, list[tuple[str, dict[str, Any]]]] | None] = queue.Queue()
        event_q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        stop_flag = threading.Event()
        voice_lock = threading.Lock()

        aggregator = StreamingTextAggregator(
            min_chars=settings.stream_segment_min_chars,
            max_chars=settings.stream_segment_max_chars,
            idle_ms=settings.stream_segment_idle_ms,
        )

        def emit_timing(step: str, ms: float | None) -> None:
            if ms is None:
                return
            event_q.put(("timing", {"step": step, "ms": ms}))
            logger.info(
                "stream_timing step=%s ms=%.2f question_len=%d",
                step,
                ms,
                len(context.question),
            )

        def enqueue_segment(text: str) -> None:
            nonlocal first_segment_ms
            text = text.strip()
            if not text:
                return
            with counters_lock:
                sid = counters["segment_id"]
                counters["segment_id"] = sid + 1

            item = Segment(segment_id=sid, text=text)
            while not stop_flag.is_set():
                try:
                    segment_q.put(item, timeout=0.25)
                    break
                except queue.Full:
                    continue
            else:
                return

            with counters_lock:
                counters["segments_enqueued"] += 1
            if first_segment_ms is None:
                first_segment_ms = (time.perf_counter() - total_t0) * 1000.0
                emit_timing("first_segment", first_segment_ms)
            event_q.put(("rag_segment", {"segment_id": sid, "text": text}))

        def rag_worker() -> None:
            nonlocal answer_so_far, rag_first_delta_ms, rag_done_ms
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
                    if stop_flag.is_set():
                        break
                    if rag_first_delta_ms is None:
                        rag_first_delta_ms = (time.perf_counter() - total_t0) * 1000.0
                        emit_timing("rag_first_delta", rag_first_delta_ms)
                    answer_so_far += delta
                    event_q.put(("rag_delta", {"delta": delta, "answer_so_far": answer_so_far}))

                    for seg_text in aggregator.flush_if_idle():
                        enqueue_segment(seg_text)

                    for seg_text in aggregator.add_delta(delta):
                        enqueue_segment(seg_text)

                for seg_text in aggregator.flush_all():
                    enqueue_segment(seg_text)
                rag_done_ms = (time.perf_counter() - total_t0) * 1000.0
                emit_timing("rag_done", rag_done_ms)
            except requests.RequestException as exc:
                event_q.put(("error", {"stage": "rag", "message": str(exc)}))
            except Exception as exc:
                event_q.put(("error", {"stage": "rag", "message": str(exc)}))
            finally:
                for _ in range(worker_count):
                    while not stop_flag.is_set():
                        try:
                            segment_q.put(None, timeout=0.25)
                            break
                        except queue.Full:
                            continue

        def tts_worker(worker_id: int) -> None:
            try:
                runtime = service.initialize()
                with voice_lock:
                    selected_voice_id, voice_data = service._choose_voice(runtime, context.voice_id)
            except Exception as exc:
                event_q.put(("error", {"stage": "tts", "message": str(exc)}))
                tts_result_q.put(None)
                return

            try:
                while not stop_flag.is_set():
                    try:
                        item = segment_q.get(timeout=0.25)
                    except queue.Empty:
                        continue
                    if item is None:
                        break

                    seg_t0 = time.perf_counter()
                    events: list[tuple[str, dict[str, Any]]] = []
                    try:
                        audio_full = runtime.tts.infer(
                            text=item.text,
                            voice=voice_data,
                            max_chars=context.max_chars,
                            temperature=context.temperature,
                        )
                        sample_rate = runtime.tts.sample_rate
                        audio_samples = int(len(audio_full))
                        events.append(
                            (
                                "tts_chunk",
                                {
                                    "segment_id": item.segment_id,
                                    "chunk_index": 0,
                                    "sample_rate": sample_rate,
                                    "audio_samples": audio_samples,
                                    "audio_duration": audio_samples / sample_rate if sample_rate else None,
                                    "audio_b64": audio_to_wav_b64(
                                        audio_full, sample_rate=sample_rate
                                    ),
                                    "voice_id": selected_voice_id,
                                    "synth_method": "infer_segment",
                                    "worker_id": worker_id,
                                },
                            )
                        )
                        events.append(
                            (
                                "tts_segment_done",
                                {
                                    "segment_id": item.segment_id,
                                    "duration_ms": (time.perf_counter() - seg_t0) * 1000.0,
                                    "emitted_chunks": 1,
                                    "worker_id": worker_id,
                                },
                            )
                        )
                    except Exception as exc:
                        events.append(
                            (
                                "error",
                                {
                                    "stage": "tts",
                                    "segment_id": item.segment_id,
                                    "message": str(exc),
                                    "worker_id": worker_id,
                                },
                            )
                        )
                    tts_result_q.put((item.segment_id, events))
            finally:
                tts_result_q.put(None)

        def tts_result_coordinator() -> None:
            nonlocal first_audio_ms, tts_done_ms
            next_segment_id = 0
            finished_workers = 0
            pending: dict[int, list[tuple[str, dict[str, Any]]]] = {}

            while not stop_flag.is_set():
                if finished_workers >= worker_count and not pending:
                    break

                try:
                    result = tts_result_q.get(timeout=0.25)
                except queue.Empty:
                    continue

                if result is None:
                    finished_workers += 1
                    continue

                segment_id, events = result
                pending[segment_id] = events

                while next_segment_id in pending:
                    ordered_events = pending.pop(next_segment_id)
                    for event_name, data in ordered_events:
                        if event_name == "tts_chunk":
                            with counters_lock:
                                counters["tts_chunks_emitted"] += 1
                            if first_audio_ms is None:
                                first_audio_ms = (time.perf_counter() - total_t0) * 1000.0
                                emit_timing("first_tts_chunk", first_audio_ms)
                        elif event_name == "tts_segment_done":
                            with counters_lock:
                                counters["tts_segments_done"] += 1
                        event_q.put((event_name, data))
                    next_segment_id += 1

            tts_done_ms = (time.perf_counter() - total_t0) * 1000.0
            emit_timing("tts_done", tts_done_ms)

        rag_thread = threading.Thread(target=rag_worker, daemon=True)
        tts_threads = [
            threading.Thread(target=tts_worker, args=(worker_id,), daemon=True)
            for worker_id in range(worker_count)
        ]
        tts_coordinator_thread = threading.Thread(target=tts_result_coordinator, daemon=True)
        rag_thread.start()
        tts_coordinator_thread.start()
        for tts_thread in tts_threads:
            tts_thread.start()

        try:
            while True:
                if (
                    not rag_thread.is_alive()
                    and all(not tts_thread.is_alive() for tts_thread in tts_threads)
                    and not tts_coordinator_thread.is_alive()
                    and event_q.empty()
                ):
                    break

                try:
                    event_name, data = event_q.get(timeout=0.25)
                    if event_name == "error":
                        with counters_lock:
                            counters["errors"] += 1
                    yield sse(event_name, data)
                except queue.Empty:
                    continue
        finally:
            stop_flag.set()
            for _ in range(worker_count):
                try:
                    segment_q.put_nowait(None)
                except queue.Full:
                    pass
            rag_thread.join(timeout=1.0)
            for tts_thread in tts_threads:
                tts_thread.join(timeout=1.0)
            tts_coordinator_thread.join(timeout=1.0)

        total_ms = (time.perf_counter() - total_t0) * 1000.0
        lag_rag_to_audio_ms: float | None = None
        if rag_first_delta_ms is not None and first_audio_ms is not None:
            lag_rag_to_audio_ms = max(0.0, first_audio_ms - rag_first_delta_ms)

        logger.info(
            "stream_summary total_ms=%.2f rag_first_delta_ms=%s first_segment_ms=%s first_audio_ms=%s rag_done_ms=%s tts_done_ms=%s segments=%d tts_chunks=%d tts_segments=%d errors=%d tts_workers=%d",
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
            worker_count,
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
                    "tts_workers": worker_count,
                },
            },
        )

    return StreamingResponse(event_stream(), media_type="text/event-stream")
