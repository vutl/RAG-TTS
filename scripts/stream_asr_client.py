"""Stream wav files to /api/asr/stream at real-time speed and measure latency.

Each file is sent as PCM16 frames paced by the audio clock (a "live" talker),
followed by trailing silence so the endpointer can close the last utterance.

Reports, per file and as p50/p95 over all files:
  first_partial_ms   audio start -> first partial transcript received (client clock)
  final_lag_ms       server lag for each final: end of speech audio arrived -> final sent
  client_final_ms    last voiced sample sent -> last final received (client clock; "voiced" =
                     |x| > --speech-thresh, so trailing silence inside the file is not counted)
  decode_ms          decode time of each final on the server

Usage:
  python scripts/stream_asr_client.py --url ws://127.0.0.1:8050/api/asr/stream samples/*.wav
  python scripts/stream_asr_client.py --fast ...   # no pacing: throughput test, lag is meaningless
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000


def load_pcm16(path: Path) -> bytes:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        # Linear resampling is enough for a test client.
        n = int(round(len(audio) * SAMPLE_RATE / sr))
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
    return (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1]


async def stream_file(
    url: str, path: Path, frame_ms: int, tail_s: float, fast: bool, speech_thresh: float = 0.01
) -> dict:
    import websockets  # installed with uvicorn[standard]

    pcm = load_pcm16(path)
    voiced = np.flatnonzero(np.abs(np.frombuffer(pcm, dtype="<i2")) > speech_thresh * 32767)
    speech_end_s = (voiced[-1] + 1) / SAMPLE_RATE if voiced.size else len(pcm) / 2 / SAMPLE_RATE
    pcm += b"\x00\x00" * int(tail_s * SAMPLE_RATE)
    frame_bytes = SAMPLE_RATE * frame_ms // 1000 * 2

    events: list[dict] = []
    t_start = None
    t_speech_end = None

    async with websockets.connect(url, max_size=None) as ws:
        ready = json.loads(await ws.recv())
        if ready.get("type") != "ready":
            raise RuntimeError(f"server did not start: {ready}")
        await ws.send(json.dumps({"type": "start", "sample_rate": SAMPLE_RATE}))

        async def receiver() -> None:
            async for raw in ws:
                ev = json.loads(raw)
                ev["_t"] = time.perf_counter()
                events.append(ev)
                if ev["type"] in ("done", "error"):
                    return

        recv_task = asyncio.create_task(receiver())
        t_start = time.perf_counter()
        for i in range(0, len(pcm), frame_bytes):
            await ws.send(pcm[i : i + frame_bytes])
            sent_s = (i + frame_bytes) / 2 / SAMPLE_RATE
            if t_speech_end is None and sent_s >= speech_end_s:
                t_speech_end = time.perf_counter()
            if not fast:
                # Pace on the audio clock, not on sleep() increments, so drift does not accumulate.
                delay = t_start + sent_s - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
        await ws.send(json.dumps({"type": "stop"}))
        await recv_task

    partials = [e for e in events if e["type"] == "partial"]
    finals = [e for e in events if e["type"] == "final"]
    errors = [e for e in events if e["type"] == "error"]
    return {
        "file": path.name,
        "backend": ready.get("backend"),
        "audio_s": round(len(pcm) / 2 / SAMPLE_RATE, 2),
        "speech_end_s": round(speech_end_s, 2),
        "text": " ".join(e["text"] for e in finals),
        "n_partials": len(partials),
        "n_finals": len(finals),
        "first_partial_ms": (partials[0]["_t"] - t_start) * 1000 if partials else None,
        "final_lag_ms": [e["lag_ms"] for e in finals if e.get("lag_ms") is not None],
        "decode_ms": [e["decode_ms"] for e in finals if e.get("decode_ms") is not None],
        "client_final_ms": (finals[-1]["_t"] - t_speech_end) * 1000 if finals and t_speech_end else None,
        "errors": [e.get("message") for e in errors],
    }


def fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:.0f}"


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", nargs="+", type=Path)
    ap.add_argument("--url", default="ws://127.0.0.1:8050/api/asr/stream")
    ap.add_argument("--frame-ms", type=int, default=100)
    ap.add_argument("--tail-s", type=float, default=1.5, help="trailing silence after each file")
    ap.add_argument("--fast", action="store_true", help="send as fast as possible (no real-time pacing)")
    ap.add_argument("--speech-thresh", type=float, default=0.01, help="amplitude that counts as voiced")
    ap.add_argument("--json", type=Path, help="write per-file results here")
    args = ap.parse_args()

    results = []
    for path in args.audio:
        r = await stream_file(args.url, path, args.frame_ms, args.tail_s, args.fast, args.speech_thresh)
        results.append(r)
        print(
            f"{r['file']}: first_partial={fmt(r['first_partial_ms'])}ms "
            f"final_lag={[round(x) for x in r['final_lag_ms']]}ms "
            f"client_final={fmt(r['client_final_ms'])}ms "
            f"decode={[round(x) for x in r['decode_ms']]}ms partials={r['n_partials']}\n  -> {r['text']}"
        )
        for err in r["errors"]:
            print(f"  ERROR: {err}")

    def col(key: str) -> list[float]:
        out: list[float] = []
        for r in results:
            v = r[key]
            out.extend(v if isinstance(v, list) else [v] if v is not None else [])
        return out

    print(f"\nbackend={results[0]['backend']}  files={len(results)}  paced={'no' if args.fast else 'real-time'}")
    print("| metric | n | p50 | p95 | max |\n|---|---|---|---|---|")
    for key in ("first_partial_ms", "final_lag_ms", "client_final_ms", "decode_ms"):
        vals = col(key)
        print(f"| {key} | {len(vals)} | {fmt(pct(vals, 50))} | {fmt(pct(vals, 95))} | {fmt(max(vals) if vals else None)} |")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
