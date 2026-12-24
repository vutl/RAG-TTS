"""Custom streaming pipeline: RAG token stream -> segments -> parallel TTS -> ordered SSE.

Threads (all daemon, all owned by one request):

    rag_worker        reads RAG SSE deltas, feeds StreamingTextAggregator,
                      puts Segment objects on ``segment_q`` (bounded, back-pressure)
    tts_worker x N    take segments, synthesize, put each audio piece on ``result_q`` as it is
                      generated (infer_stream), then close the segment
    coordinator       OrderedStreamBuffer: pieces of the current segment pass through at once,
                      later segments are held, so audio is still released in segment order
    generator (main)  drains ``event_q`` and yields SSE frames to the client

Clocks:
    ``t0``          start of this generator (RAG + TTS only)
    ``request_t0``  when the HTTP request arrived (includes upload + ASR), if the
                    caller passes it in ``StreamContext.request_t0``. Timings
                    with an ``e2e_`` prefix are measured from this clock.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any, Iterator

import requests
from fastapi.responses import StreamingResponse

from rag_tts_app.core.settings import Settings
from rag_tts_app.services.ordered_buffer import OrderedStreamBuffer
from rag_tts_app.services.rag_stream_client import RagStreamClient
from rag_tts_app.services.rag_tts_service import RagTtsService
from rag_tts_app.services.streaming_pipeline_common import audio_to_wav_b64, sse
from rag_tts_app.services.streaming_pipeline_models import Segment, StreamContext
from rag_tts_app.services.streaming_text_aggregator import StreamingTextAggregator


logger = logging.getLogger(__name__)

_POLL_S = 0.1
_MAX_WORKERS = 4

Event = tuple[str, dict[str, Any]]


def start_streaming_pipeline(
    *,
    service: RagTtsService,
    settings: Settings,
    context: StreamContext,
) -> StreamingResponse:
    return StreamingResponse(
        _event_stream(service=service, settings=settings, context=context),
        media_type="text/event-stream",
    )


def _event_stream(*, service: RagTtsService, settings: Settings, context: StreamContext):
    """SSE framing of ``iter_pipeline_events``."""
    for name, data in iter_pipeline_events(service=service, settings=settings, context=context):
        yield sse(name, data)


def iter_pipeline_events(*, service: RagTtsService, settings: Settings, context: StreamContext):
    """Yield ``(event_name, payload)`` tuples. Transport-agnostic: the SSE route
    and the voice WebSocket both consume this. Setting ``context.cancel`` (barge-in)
    stops all worker threads and ends the stream with ``done`` + ``cancelled: true``."""
    t0 = time.perf_counter()
    request_t0 = context.request_t0

    def since(clock: float | None) -> float | None:
        return None if clock is None else (time.perf_counter() - clock) * 1000.0

    # --- 1. Resolve the TTS runtime and voice once, before any thread starts. --
    # All workers share this runtime. Doing it here means a TTS failure is
    # reported immediately instead of leaving the RAG thread blocked on a full
    # queue that nobody consumes.
    try:
        runtime = service.initialize()
        voice_id, voice_data = service._choose_voice(runtime, context.voice_id)
    except Exception as exc:  # noqa: BLE001 - surfaced to the client as an event
        logger.exception("TTS runtime init failed")
        yield "error", {"stage": "tts_init", "message": str(exc)}
        yield "done", {"question": context.question, "answer": "", "timings": {}, "counters": {"errors": 1}}
        return

    worker_count = max(1, min(int(context.tts_workers or 1), _MAX_WORKERS))
    segment_q: queue.Queue[Segment | None] = queue.Queue(maxsize=16)
    # ("item", segment_id, event) for each event of a segment, ("close", segment_id, None) after its
    # last one, None when a worker exits.
    result_q: queue.Queue[tuple[str, int, Event | None] | None] = queue.Queue()
    stream_pieces = bool(getattr(settings, "tts_stream_pieces", True)) and hasattr(runtime.tts, "infer_stream")
    event_q: queue.Queue[Event] = queue.Queue()
    stop_flag = threading.Event()

    lock = threading.Lock()
    timings: dict[str, float] = {}
    counters = {"segments_enqueued": 0, "tts_chunks_emitted": 0, "tts_segments_done": 0, "errors": 0}
    state = {"answer": "", "next_segment_id": 0}

    def mark(step: str, ms: float | None) -> None:
        """Record a timing once (first occurrence wins) and stream it to the client."""
        if ms is None:
            return
        with lock:
            if step in timings:
                return
            timings[step] = ms
        event_q.put(("timing", {"step": step, "ms": ms}))
        logger.info("stream_timing step=%s ms=%.2f", step, ms)

    def put_until_stopped(q: queue.Queue, item: Any) -> bool:
        while not stop_flag.is_set():
            try:
                q.put(item, timeout=_POLL_S)
                return True
            except queue.Full:
                continue
        return False

    def enqueue_segment(raw_text: str) -> None:
        # The UI shows the raw answer (rag_delta); TTS gets Markdown-free text.
        raw_text = raw_text.strip()
        text = service.speech_text(raw_text)
        if not text:
            return
        with lock:
            sid = state["next_segment_id"]
            state["next_segment_id"] = sid + 1
        if not put_until_stopped(segment_q, Segment(segment_id=sid, text=text)):
            return
        with lock:
            counters["segments_enqueued"] += 1
        mark("first_segment", since(t0))
        event_q.put(("rag_segment", {"segment_id": sid, "text": text, "raw_text": raw_text}))

    # --- 2. RAG producer ----------------------------------------------------
    def rag_worker() -> None:
        aggregator = StreamingTextAggregator(
            min_chars=settings.stream_segment_min_chars,
            max_chars=settings.stream_segment_max_chars,
            idle_ms=settings.stream_segment_idle_ms,
            first_min_chars=settings.stream_first_segment_min_chars,
            first_max_chars=settings.stream_first_segment_max_chars,
        )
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
                mark("rag_first_delta", since(t0))
                with lock:
                    state["answer"] += delta
                    answer_so_far = state["answer"]
                event_q.put(("rag_delta", {"delta": delta, "answer_so_far": answer_so_far}))

                for seg_text in aggregator.flush_if_idle():
                    enqueue_segment(seg_text)
                for seg_text in aggregator.add_delta(delta):
                    enqueue_segment(seg_text)

            for seg_text in aggregator.flush_all():
                enqueue_segment(seg_text)
            mark("rag_done", since(t0))
        except requests.RequestException as exc:
            event_q.put(("error", {"stage": "rag", "message": str(exc)}))
        except Exception as exc:  # noqa: BLE001
            logger.exception("RAG worker failed")
            event_q.put(("error", {"stage": "rag", "message": str(exc)}))
        finally:
            # One sentinel per worker so every worker exits its loop.
            for _ in range(worker_count):
                if not put_until_stopped(segment_q, None):
                    break

    # --- 3. TTS consumers ---------------------------------------------------
    def tts_worker(worker_id: int) -> None:
        try:
            while not stop_flag.is_set():
                try:
                    item = segment_q.get(timeout=_POLL_S)
                except queue.Empty:
                    continue
                if item is None:
                    break
                for event in _synthesize_segment(item, worker_id):
                    result_q.put(("item", item.segment_id, event))
                result_q.put(("close", item.segment_id, None))
        finally:
            result_q.put(None)

    def _synthesize_segment(item: Segment, worker_id: int) -> Iterator[Event]:
        seg_t0 = time.perf_counter()
        sample_rate = runtime.tts.sample_rate
        kwargs = dict(text=item.text, voice=voice_data, max_chars=context.max_chars, temperature=context.temperature)
        method = "infer_stream" if stream_pieces else "infer_segment"
        pieces = None
        emitted = 0
        total_samples = 0
        first_piece_ms = None
        try:
            pieces = runtime.tts.infer_stream(**kwargs) if stream_pieces else iter([runtime.tts.infer(**kwargs)])
            for audio in pieces:
                if stop_flag.is_set():  # barge-in or client gone: stop generating
                    break
                n_samples = int(len(audio))
                if n_samples == 0:
                    continue
                if first_piece_ms is None:
                    first_piece_ms = (time.perf_counter() - seg_t0) * 1000.0
                total_samples += n_samples
                yield (
                    "tts_chunk",
                    {
                        "segment_id": item.segment_id,
                        "chunk_index": emitted,
                        "sample_rate": sample_rate,
                        "audio_samples": n_samples,
                        "audio_duration": n_samples / sample_rate if sample_rate else None,
                        "audio_b64": audio_to_wav_b64(audio, sample_rate=sample_rate),
                        "voice_id": voice_id,
                        "synth_method": method,
                        "worker_id": worker_id,
                    },
                )
                emitted += 1
        except Exception as exc:  # noqa: BLE001 - one bad segment must not kill the stream
            yield ("error", {"stage": "tts", "segment_id": item.segment_id, "message": str(exc), "worker_id": worker_id})
            return
        finally:
            close = getattr(pieces, "close", None)
            if close is not None:
                close()  # an abandoned VieNeu stream cancels its remaining frames

        synth_ms = (time.perf_counter() - seg_t0) * 1000.0
        audio_s = total_samples / sample_rate if sample_rate else None
        yield (
            "tts_segment_done",
            {
                "segment_id": item.segment_id,
                "duration_ms": synth_ms,
                "first_piece_ms": first_piece_ms,
                # TTS real-time factor for this segment: < 1 means faster than playback.
                "rtf": (synth_ms / 1000.0) / audio_s if audio_s else None,
                "text_chars": len(item.text),
                "emitted_chunks": emitted,
                "worker_id": worker_id,
            },
        )

    # --- 4. Ordering coordinator -------------------------------------------
    def coordinator() -> None:
        buffer: OrderedStreamBuffer[Event] = OrderedStreamBuffer()
        finished_workers = 0
        while not stop_flag.is_set() and finished_workers < worker_count:
            try:
                result = result_q.get(timeout=_POLL_S)
            except queue.Empty:
                continue
            if result is None:
                finished_workers += 1
                continue
            kind, segment_id, event = result
            released = buffer.push(segment_id, event) if kind == "item" else buffer.close(segment_id)
            for name, data in released:
                if name == "tts_chunk":
                    with lock:
                        counters["tts_chunks_emitted"] += 1
                    mark("first_tts_chunk", since(t0))
                    mark("e2e_first_tts_chunk", since(request_t0))
                elif name == "tts_segment_done":
                    with lock:
                        counters["tts_segments_done"] += 1
                event_q.put((name, data))
        if buffer.pending_count:
            logger.warning("coordinator exited with %d out-of-order results pending", buffer.pending_count)
        mark("tts_done", since(t0))

    threads = [threading.Thread(target=rag_worker, name="rag", daemon=True)]
    threads += [threading.Thread(target=tts_worker, args=(i,), name=f"tts-{i}", daemon=True) for i in range(worker_count)]
    coordinator_thread = threading.Thread(target=coordinator, name="coordinator", daemon=True)
    threads.append(coordinator_thread)
    for th in threads:
        th.start()

    # --- 5. Main loop: forward events to the client -------------------------
    cancel = context.cancel
    cancelled = False
    try:
        while True:
            if cancel is not None and cancel.is_set():
                cancelled = True
                break
            try:
                name, data = event_q.get(timeout=_POLL_S)
            except queue.Empty:
                if not any(th.is_alive() for th in threads) and event_q.empty():
                    break
                continue
            if name == "error":
                with lock:
                    counters["errors"] += 1
            yield name, data
    finally:
        # Also reached when the client disconnects (GeneratorExit).
        stop_flag.set()
        for th in threads:
            th.join(timeout=1.0)

    total_ms = since(t0) or 0.0
    rag_first = timings.get("rag_first_delta")
    first_audio = timings.get("first_tts_chunk")
    summary_timings = {
        "total": total_ms / 1000.0,
        "total_ms": total_ms,
        "e2e_total_ms": since(request_t0),
        "first_audio_ms": first_audio,
        "e2e_first_audio_ms": timings.get("e2e_first_tts_chunk"),
        "rag_first_delta_ms": rag_first,
        "first_segment_ms": timings.get("first_segment"),
        "rag_done_ms": timings.get("rag_done"),
        "tts_done_ms": timings.get("tts_done"),
        "rag_to_first_audio_ms": max(0.0, first_audio - rag_first) if rag_first is not None and first_audio is not None else None,
    }
    logger.info("stream_summary timings=%s counters=%s tts_workers=%d", summary_timings, counters, worker_count)

    yield (
        "done",
        {
            "question": context.question,
            "answer": state["answer"],
            "cancelled": cancelled,
            "timings": summary_timings,
            "counters": {**counters, "tts_workers": worker_count},
        },
    )
