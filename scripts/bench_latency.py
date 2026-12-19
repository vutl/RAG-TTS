#!/usr/bin/env python3
"""Measure voice-pipeline latency against a running RAG-TTS server.

What is measured (per run):
  server side (from SSE events, no network/browser):
    asr_ms               ASR wall time (load + resample + decode)
    asr_rtf              ASR decode time / audio duration
    rag_first_delta_ms   first LLM token, measured from the start of the RAG/TTS stage
    first_audio_ms       first TTS chunk ready, from the start of the RAG/TTS stage
    e2e_first_audio_ms   first TTS chunk ready, from request arrival (upload + ASR + RAG + TTS)
  client side:
    client_first_audio_ms  time from sending the request to receiving the first tts_chunk
                           (adds network + SSE framing; still excludes browser decode/playback)

"End of speech -> first audio" in the portfolio corresponds to client_first_audio_ms
plus browser audio scheduling (tens of ms). The audio is uploaded only after the user
stops recording, so recording time is never included.

Usage:
  python scripts/bench_latency.py --audio samples/*.wav --runs 5 --warmup 1 \
      --url http://127.0.0.1:8050/api/pipeline/stt-rag-tts/stream --workers 1 2 3
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from datetime import datetime
from pathlib import Path

import requests


METRICS = [
    "asr_ms",
    "asr_rtf",
    "rag_first_delta_ms",
    "first_audio_ms",
    "e2e_first_audio_ms",
    "client_first_audio_ms",
    "client_total_ms",
]


def iter_sse(resp: requests.Response):
    event, data_lines = None, []
    for raw in resp.iter_lines(decode_unicode=True):
        if raw is None:
            continue
        if raw == "":
            if event is not None:
                yield event, json.loads("\n".join(data_lines)) if data_lines else {}
            event, data_lines = None, []
            continue
        if raw.startswith("event:"):
            event = raw[6:].strip()
        elif raw.startswith("data:"):
            data_lines.append(raw[5:].strip())


def run_once(url: str, audio: Path, workers: int, timeout: int) -> dict:
    row: dict = {"audio": audio.name, "workers": workers}
    t_send = time.perf_counter()
    with audio.open("rb") as fh, requests.post(
        url,
        files={"audio": (audio.name, fh, "audio/wav")},
        data={"tts_workers": str(workers)},
        stream=True,
        timeout=(10, timeout),
    ) as resp:
        resp.raise_for_status()
        for name, data in iter_sse(resp):
            now_ms = (time.perf_counter() - t_send) * 1000.0
            if name == "asr_done":
                t = data.get("timings", {})
                row["transcript"] = data.get("transcript")
                row["asr_ms"] = t.get("asr_ms", (t.get("asr") or 0) * 1000.0)
                row["asr_rtf"] = t.get("asr_rtf")
                row["audio_s"] = t.get("asr_audio_s")
            elif name == "tts_chunk" and "client_first_audio_ms" not in row:
                row["client_first_audio_ms"] = now_ms
            elif name == "error":
                row.setdefault("errors", []).append(data)
            elif name == "done":
                t = data.get("timings", {})
                for key in ("rag_first_delta_ms", "first_audio_ms", "e2e_first_audio_ms", "total_ms"):
                    row[key] = t.get(key)
                row["segments"] = data.get("counters", {}).get("segments_enqueued")
    row["client_total_ms"] = (time.perf_counter() - t_send) * 1000.0
    return row


def pct(values: list[float], q: float) -> float:
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def summarize(rows: list[dict]) -> dict:
    out = {}
    for m in METRICS:
        vals = [r[m] for r in rows if isinstance(r.get(m), (int, float))]
        if vals:
            out[m] = {
                "n": len(vals),
                "p50": pct(vals, 0.5),
                "p95": pct(vals, 0.95),
                "min": min(vals),
                "max": max(vals),
                "mean": statistics.fmean(vals),
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8050/api/pipeline/stt-rag-tts/stream")
    ap.add_argument("--audio", nargs="+", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=5, help="measured runs per audio file per worker setting")
    ap.add_argument("--warmup", type=int, default=1, help="unmeasured runs before measuring (warm caches)")
    ap.add_argument("--workers", type=int, nargs="+", default=[2])
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--hardware", default="", help="free-text note, e.g. 'RTX 3090 24GB, i9-12900K'")
    ap.add_argument("--out", type=Path, default=Path("outputs/benchmarks"))
    args = ap.parse_args()

    report = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "url": args.url,
        "hardware": args.hardware,
        "client_platform": platform.platform(),
        "runs_per_file": args.runs,
        "warmup": args.warmup,
        "settings": {},
    }

    first = True
    n_failed_total = 0
    for workers in args.workers:
        rows = []
        for _ in range(args.warmup):
            cold = run_once(args.url, args.audio[0], workers, args.timeout)
            if first:
                report["cold_start_run"] = cold  # first request after server start, if fresh
                first = False
        for audio in args.audio:
            for i in range(args.runs):
                row = run_once(args.url, audio, workers, args.timeout)
                row["run"] = i
                rows.append(row)
                if row.get("errors"):
                    err = row["errors"][0]
                    print(f"[w={workers}] {audio.name} run={i} ERROR at {err.get('stage', '?')}: {err.get('message', err)}")
                    continue
                print(
                    f"[w={workers}] {audio.name} run={i} asr={row.get('asr_ms', 0):.0f}ms "
                    f"first_audio(e2e)={row.get('e2e_first_audio_ms') or 0:.0f}ms "
                    f"client={row.get('client_first_audio_ms') or 0:.0f}ms"
                )
        ok_rows = [r for r in rows if not r.get("errors")]
        n_failed = len(rows) - len(ok_rows)
        n_failed_total += n_failed
        # failed runs return early and would look fast: keep them out of the statistics
        report["settings"][f"workers={workers}"] = {
            "summary": summarize(ok_rows),
            "n_ok": len(ok_rows),
            "n_failed": n_failed,
            "rows": rows,
        }

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = args.out / f"latency_{stamp}.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [f"# Latency benchmark {report['created']}", "", f"Hardware: {args.hardware or 'n/a'}", ""]
    for key, block in report["settings"].items():
        lines += [f"## {key}", "", f"runs ok: {block['n_ok']}, failed: {block['n_failed']}", "", "| metric | n | p50 | p95 | min | max |", "|---|---|---|---|---|---|"]
        for m, s in block["summary"].items():
            lines.append(f"| {m} | {s['n']} | {s['p50']:.2f} | {s['p95']:.2f} | {s['min']:.2f} | {s['max']:.2f} |")
        lines.append("")
    md_path = json_path.with_suffix(".md")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"[saved] {json_path}\n[saved] {md_path}")
    if n_failed_total:
        raise SystemExit(f"{n_failed_total} run(s) failed; see 'errors' in {json_path}")


if __name__ == "__main__":
    main()
