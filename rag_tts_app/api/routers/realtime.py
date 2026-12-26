"""Real-time WebSocket endpoints.

Audio in: binary frames of PCM signed 16-bit little-endian, mono, 16 kHz
(any frame size; 20–100 ms is typical). Control and results: JSON text frames.

/api/asr/stream   streaming ASR only
    client -> {"type": "start", "sample_rate": 16000}   (optional, validates format)
              <binary PCM frames>
              {"type": "stop"}                           flush and finish
    server -> {"type": "ready", backend, ...}
              {"type": "partial" | "final", text, segment_id, start_s, end_s, decode_ms, lag_ms}
              {"type": "done"} | {"type": "error", message}

/api/voice/ws     full voice turn loop: streaming ASR -> RAG -> TTS
    client -> same audio protocol; "start" may also carry workspace_id,
              document_ids, system_prompt_id, voice_id, tts_workers, barge_in
    server -> ASR events as above, then for each final transcript a *turn*:
              {"type": "turn_start", turn_id, question}
              pipeline events (rag_delta, rag_segment, tts_chunk, timing, done, error)
              each tagged with turn_id. If the user starts speaking while a turn
              is being generated and barge_in is on: {"type": "barge_in", turn_id},
              the turn is cancelled server-side and the client must stop playback.
              After the turn's done event no barge_in is sent: the client stops
              what is still playing on the first partial.

lag_ms = wall time when the event was sent - wall time when the audio at end_s
arrived. For a final this is the user-visible "end of speech -> transcript"
latency on the server: VAD/endpoint hangover + decode time.
"""

from __future__ import annotations

import asyncio
import bisect
import json
import logging
import threading
import time
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool

from rag_tts_app.api.dependencies import get_app_settings, get_rag_tts_service, get_streaming_asr_engine
from rag_tts_app.core.settings import Settings
from rag_tts_app.services.rag_tts_service import RagTtsService
from rag_tts_app.services.streaming_asr.engine import StreamingAsrEngine
from rag_tts_app.services.streaming_asr.events import AsrEvent
from rag_tts_app.services.streaming_pipeline_custom import iter_pipeline_events
from rag_tts_app.services.streaming_pipeline_models import StreamContext


logger = logging.getLogger(__name__)
router = APIRouter(tags=["realtime"])

SAMPLE_RATE = 16000
MAX_FRAME_BYTES = SAMPLE_RATE * 2 * 2  # 2 s of audio per frame is plenty
MAX_HISTORY_TURNS = 6
# A user who pauses mid-question for longer than the VAD hangover (0.5 s) produces two finals: the
# first starts a turn, the second barges in on it and was answered on its own ("trước bao nhiêu
# ngày" -> "not in the documents"). Speech that resumes within this gap after the end of the
# question of an interrupted or still running turn is treated as the rest of that question.
# 0 disables; the "start" message may override it ("continuation_gap_s").
CONTINUATION_GAP_S = 1.5


def pcm16_to_float32(payload: bytes) -> np.ndarray:
    if len(payload) % 2:
        raise ValueError("PCM16 frame must have an even number of bytes")
    return np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0


class ArrivalClock:
    """Maps audio time -> wall-clock time at which that audio reached the server."""

    def __init__(self) -> None:
        self._cum: list[int] = []
        self._wall: list[float] = []
        self.samples = 0

    def add(self, n: int) -> None:
        self.samples += n
        self._cum.append(self.samples)
        self._wall.append(time.perf_counter())

    def wall_at(self, audio_s: float) -> float | None:
        i = bisect.bisect_left(self._cum, int(audio_s * SAMPLE_RATE))
        return self._wall[min(i, len(self._wall) - 1)] if self._wall else None


def asr_payload(ev: AsrEvent, clock: ArrivalClock) -> dict:
    arrived = clock.wall_at(ev.end_s)
    lag = (time.perf_counter() - arrived) * 1000.0 if arrived is not None else None
    return {**ev.to_dict(), "lag_ms": lag}


class Sender:
    """Serialize sends: the receive loop and the turn task both write to the socket."""

    def __init__(self, ws: WebSocket) -> None:
        self.ws = ws
        self._lock = asyncio.Lock()
        self.closed = False

    async def send(self, payload: dict) -> None:
        if self.closed:
            return
        async with self._lock:
            try:
                await self.ws.send_text(json.dumps(payload, ensure_ascii=False))
            except (WebSocketDisconnect, RuntimeError):
                self.closed = True


async def _open_session(ws: WebSocket, sender: Sender, engine: StreamingAsrEngine):
    try:
        session = await run_in_threadpool(engine.new_session)
    except Exception as exc:  # noqa: BLE001
        logger.exception("streaming ASR init failed")
        await sender.send({"type": "error", "stage": "asr_init", "message": str(exc)})
        await ws.close()
        return None
    await sender.send({"type": "ready", **engine.describe()})
    return session


def _check_start(ctrl: dict) -> str | None:
    rate = int(ctrl.get("sample_rate", SAMPLE_RATE))
    if rate != SAMPLE_RATE:
        return f"sample_rate must be {SAMPLE_RATE} (got {rate}); resample on the client"
    return None


# ---------------------------------------------------------------- ASR only --

@router.websocket("/asr/stream")
async def asr_stream(ws: WebSocket, engine: StreamingAsrEngine = Depends(get_streaming_asr_engine)) -> None:
    await ws.accept()
    sender = Sender(ws)
    session = await _open_session(ws, sender, engine)
    if session is None:
        return
    clock = ArrivalClock()
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                return
            if msg.get("bytes") is not None:
                if len(msg["bytes"]) > MAX_FRAME_BYTES:
                    await sender.send({"type": "error", "message": "frame too large"})
                    continue
                samples = pcm16_to_float32(msg["bytes"])
                clock.add(len(samples))
                # Decoding is CPU-bound: keep it off the event loop.
                for ev in await run_in_threadpool(session.accept, samples):
                    await sender.send(asr_payload(ev, clock))
            elif msg.get("text"):
                ctrl = json.loads(msg["text"])
                if ctrl.get("type") == "start" and (err := _check_start(ctrl)):
                    await sender.send({"type": "error", "message": err})
                    await ws.close()
                    return
                if ctrl.get("type") == "stop":
                    for ev in await run_in_threadpool(session.finish):
                        await sender.send(asr_payload(ev, clock))
                    await sender.send({"type": "done", "audio_s": clock.samples / SAMPLE_RATE})
                    await ws.close()
                    return
    except WebSocketDisconnect:
        return


# --------------------------------------------------------------- voice loop --

class VoiceConversation:
    """One connection = one conversation: keeps history, runs at most one turn."""

    def __init__(self, sender: Sender, service: RagTtsService, settings: Settings) -> None:
        self.sender = sender
        self.service = service
        self.settings = settings
        self.options: dict[str, Any] = {"barge_in": True}
        self.history: list[list[str]] = []
        self._turn_id = 0
        self._task: asyncio.Task | None = None
        self._cancel: threading.Event | None = None
        self._last_question: tuple[str, float] | None = None  # (question, audio end_s) of the last turn
        self._last_turn_interrupted = False

    @property
    def turn_active(self) -> bool:
        return self._task is not None and not self._task.done()

    async def on_asr_event(self, ev: AsrEvent, clock: ArrivalClock) -> None:
        await self.sender.send(asr_payload(ev, clock))
        if ev.type == "partial" and self.turn_active and self.options.get("barge_in", True):
            # Do not wait here: this is the audio receive loop, and the pipeline can
            # take up to a TTS segment to wind down. start_turn() waits instead.
            await self.cancel_turn(reason="barge_in", wait=False)
        elif ev.type == "final":
            question = self._continued_question(ev)
            self._last_question = (question, ev.end_s)
            await self.start_turn(question, speech_end_wall=clock.wall_at(ev.end_s))

    def _continued_question(self, ev: AsrEvent) -> str:
        """Prefix the previous question if this final continues it (see CONTINUATION_GAP_S)."""
        gap_s = float(self.options.get("continuation_gap_s", CONTINUATION_GAP_S))
        prev = self._last_question
        if gap_s <= 0 or prev is None or not (self.turn_active or self._last_turn_interrupted):
            return ev.text
        if ev.start_s - prev[1] > gap_s:
            return ev.text
        return f"{prev[0]} {ev.text}"

    async def start_turn(self, question: str, *, speech_end_wall: float | None) -> None:
        if self.turn_active:
            await self.cancel_turn(reason="superseded")
        self._last_turn_interrupted = False
        self._turn_id += 1
        self._cancel = threading.Event()
        o = self.options
        ctx = StreamContext(
            question=question,
            workspace_id=str(o.get("workspace_id") or self.settings.workspace_id),
            document_ids=list(o.get("document_ids") or []),
            system_prompt_id=str(o.get("system_prompt_id") or self.settings.system_prompt_id),
            history=self.history[-MAX_HISTORY_TURNS:],
            voice_id=o.get("voice_id"),
            max_chars=int(o.get("max_chars", 256)),
            temperature=float(o.get("temperature", 0.7)),
            timeout=int(o.get("timeout", 180)),
            tts_workers=max(1, min(int(o.get("tts_workers", self.settings.tts_workers)), 4)),
            # e2e_* timings are then measured from the moment the end of the
            # user's speech reached the server.
            request_t0=speech_end_wall,
            cancel=self._cancel,
        )
        await self.sender.send({"type": "turn_start", "turn_id": self._turn_id, "question": question})
        self._task = asyncio.create_task(self._run_turn(ctx, self._turn_id))

    async def _run_turn(self, ctx: StreamContext, turn_id: int) -> None:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        def produce() -> None:
            try:
                for item in iter_pipeline_events(service=self.service, settings=self.settings, context=ctx):
                    loop.call_soon_threadsafe(q.put_nowait, item)
            except Exception as exc:  # noqa: BLE001
                logger.exception("voice turn failed")
                loop.call_soon_threadsafe(q.put_nowait, ("error", {"stage": "turn", "message": str(exc)}))
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        threading.Thread(target=produce, name=f"turn-{turn_id}", daemon=True).start()
        while (item := await q.get()) is not None:
            name, data = item
            await self.sender.send({**data, "type": name, "turn_id": turn_id})
            if name == "done" and not data.get("cancelled") and data.get("answer"):
                self.history.append([ctx.question, data["answer"]])

    async def cancel_turn(self, *, reason: str, wait: bool = True) -> None:
        if not self.turn_active:
            return
        assert self._cancel is not None and self._task is not None
        if not self._cancel.is_set():  # notify once, even if more partials arrive while winding down
            await self.sender.send({"type": "barge_in" if reason == "barge_in" else "turn_cancelled", "turn_id": self._turn_id})
            self._cancel.set()
            self._last_turn_interrupted = reason == "barge_in"
        if wait:
            await self._task

    async def wait(self) -> None:
        if self._task is not None:
            await self._task


@router.websocket("/voice/ws")
async def voice_ws(
    ws: WebSocket,
    engine: StreamingAsrEngine = Depends(get_streaming_asr_engine),
    service: RagTtsService = Depends(get_rag_tts_service),
    settings: Settings = Depends(get_app_settings),
) -> None:
    await ws.accept()
    sender = Sender(ws)
    session = await _open_session(ws, sender, engine)
    if session is None:
        return
    convo = VoiceConversation(sender, service, settings)
    clock = ArrivalClock()
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                if len(msg["bytes"]) > MAX_FRAME_BYTES:
                    continue
                samples = pcm16_to_float32(msg["bytes"])
                clock.add(len(samples))
                for ev in await run_in_threadpool(session.accept, samples):
                    await convo.on_asr_event(ev, clock)
            elif msg.get("text"):
                ctrl = json.loads(msg["text"])
                kind = ctrl.get("type")
                if kind == "start":
                    if err := _check_start(ctrl):
                        await sender.send({"type": "error", "message": err})
                        break
                    convo.options.update({k: v for k, v in ctrl.items() if k not in {"type", "sample_rate"}})
                elif kind == "stop":
                    for ev in await run_in_threadpool(session.finish):
                        await convo.on_asr_event(ev, clock)
                    await convo.wait()
                    await sender.send({"type": "done"})
                    break
                elif kind == "cancel":
                    await convo.cancel_turn(reason="client")
    except WebSocketDisconnect:
        pass
    finally:
        sender.closed = True
        await convo.cancel_turn(reason="disconnect")
        try:
            await ws.close()
        except RuntimeError:
            pass
