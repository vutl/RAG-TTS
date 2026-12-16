# RAG-TTS — Architecture

A Vietnamese voice assistant: the user speaks, the system answers from internal documents, and speaks the answer back. The answer starts playing while the LLM is still generating.

This repository is the **voice layer**. The document RAG service (ingestion, hybrid retrieval, LangGraph agent, LLM serving) is a separate service it talks to over HTTP/SSE.

> Origin: I built the first version of this pipeline at ATIN. This repository is my independent continuation of it: refactored, tested, instrumented, with the latency fixes listed in [Changes since the ATIN version](#changes-since-the-atin-version).

---

## 1. System view

```mermaid
flowchart LR
    subgraph Browser
        MIC[Microphone<br/>MediaRecorder] -->|webm/opus| UP[multipart upload]
        PLAY[Web Audio scheduler<br/>gapless playback]
    end

    subgraph Voice["RAG-TTS server (this repo, FastAPI)"]
        ASR["ASR<br/>Zipformer RNN-T 30M<br/>int8 ONNX, sherpa-onnx, CPU"]
        AGG["StreamingTextAggregator<br/>tokens → speakable segments"]
        Q[("segment queue<br/>bounded, 16")]
        TTS["TTS worker pool (N)<br/>VieNeu-TTS on GPU"]
        ORD["OrderedResultBuffer<br/>re-sequence by segment_id"]
        SSE["SSE emitter"]
    end

    subgraph RAG["RAG service (separate, team-built)"]
        RET["hybrid retrieval<br/>BM25 + dense, RRF, reranker"]
        LLM["LLM via vLLM<br/>streams tokens"]
    end

    UP --> ASR -->|transcript| RAG
    RET --> LLM
    LLM -->|SSE deltas| AGG --> Q --> TTS --> ORD --> SSE -->|tts_chunk: base64 WAV| PLAY
```

| Component | Model / tech | Where it runs | Why this choice |
|---|---|---|---|
| ASR | `hynt/Zipformer-30M-RNNT-6000h`: Zipformer encoder + pruned RNN-Transducer, ~30M params, trained on ~6,000 h of Vietnamese; int8 ONNX through `sherpa-onnx` `OfflineRecognizer` | **CPU**, 4 threads | Small enough to run on CPU (RTF is reported per request in `asr_done`), which keeps the GPU free for the LLM and TTS. A transducer has an internal label-dependent predictor, so it does not need an external LM the way CTC does. |
| RAG | separate service: `/chat?stream=true` | GPU (vLLM) | Owned by the RAG team; this repo is a client. |
| Segmenter | `StreamingTextAggregator` | CPU | TTS needs whole phrases: too short sounds choppy, too long delays the first audio. |
| TTS | VieNeu-TTS: LM backbone (`pnnbao-ump/VieNeu-TTS`) generates neural-codec tokens; `neuphonic/distill-neucodec` decodes them to 24 kHz audio. Preset voices are cached. | **GPU** (falls back to CPU "turbo" mode on CUDA OOM) | Natural Vietnamese prosody, but autoregressive, so it is slow per character. That is the bottleneck this design works around. |
| Transport | Server-Sent Events | — | One-way server → browser stream, works over plain HTTP, easy to debug. (Trade-off: see §6. The real-time mode in §4 uses a WebSocket instead.) |

---

## 2. One request, step by step

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser
    participant S as RAG-TTS (FastAPI)
    participant A as ASR (threadpool)
    participant R as RAG service
    participant W as TTS workers
    participant O as Ordered buffer

    B->>S: POST /api/pipeline/stt-rag-tts/stream (audio)
    Note over S: request_t0
    S->>A: run_in_threadpool(transcribe)
    A-->>S: transcript + {audio_s, decode_s, rtf}
    S-->>B: event: asr_done
    Note over S: t0 (RAG/TTS stage starts)
    S->>R: POST /chat?stream=true
    loop token stream
        R-->>S: delta
        S-->>B: event: rag_delta
        S->>S: aggregator.add_delta() → segment?
        S->>W: segment k (queue)
        S-->>B: event: rag_segment
    end
    par parallel synthesis
        W->>O: (k, audio) when done, any order
    end
    O-->>S: release 0,1,2… strictly in order
    S-->>B: event: tts_chunk (segment k)
    Note over B: first audio plays (first_audio_ms / e2e_first_audio_ms)
    S-->>B: event: done {timings, counters}
```

---

## 3. Inside the streaming stage: threads and queues

```mermaid
flowchart TB
    subgraph request["one SSE request = one generator + 3+N threads"]
        RW["rag_worker thread<br/>reads RAG SSE<br/>feeds aggregator"]
        SQ[("segment_q<br/>maxsize=16<br/>back-pressure")]
        T1["tts_worker 0"]
        T2["tts_worker 1"]
        TN["tts_worker N-1"]
        RQ[("result_q<br/>(segment_id, events)")]
        CO["coordinator thread<br/>OrderedResultBuffer"]
        EQ[("event_q")]
        GEN["generator (main)<br/>yields SSE frames"]
    end
    RW -->|Segment| SQ
    SQ --> T1 & T2 & TN
    T1 & T2 & TN --> RQ --> CO -->|in order| EQ --> GEN
    RW -->|rag_delta, rag_segment, timing| EQ
    RW -. "N × None sentinels when RAG ends" .-> SQ
    T1 & T2 & TN -. "None when worker exits" .-> RQ
```

**Shutdown protocol.** When the RAG stream ends, `rag_worker` puts one `None` per worker on `segment_q`. Each worker exits and puts `None` on `result_q`. The coordinator stops after it has counted N of them. The generator stops once every thread has exited and `event_q` is empty. If the client disconnects, the generator's `finally` sets `stop_flag`, and every blocking `put`/`get` polls that flag every 250 ms, so no thread is left blocked.

**Why ordering is needed.** With N workers, segment 2 (short) can finish before segment 1 (long). The browser schedules audio in arrival order, so without re-sequencing the answer would be spoken out of order. `OrderedResultBuffer` keeps early results and releases the longest in-order run once the missing one arrives. A failed segment still produces an `error` result, so one failure cannot block the sequence.

**Why 2 workers beat 1, and 3+ do not help.** One segment's synthesis does not use the whole machine: autoregressive token generation on the GPU alternates with CPU work (codec decode, WAV encode, base64, Python overhead). A second worker fills those gaps. With 3 or more, workers contend for the same GPU and runtime (the backbone is configured with `memory_util=0.3` and `max_batch_size=4`) and for the GIL, so each segment gets slower and the *first* segment, which is what the user waits for, gets slower too. The structural fix is a single batched TTS server instead of threads sharing one model (see §6).

---

## 4. Real-time mode: streaming ASR over WebSocket (`/ui/live`)

Upload mode (§1–3) has three costs: the user has to press stop, ASR starts only after the whole file arrives, and the user cannot interrupt the answer. Real-time mode keeps the same RAG → TTS pipeline but replaces the front end: the browser streams microphone audio over one WebSocket, the server transcribes while the user is speaking, an endpointer decides when the user has finished, and speaking during the answer interrupts it (barge-in).

```mermaid
flowchart LR
    subgraph Browser["Browser (/ui/live)"]
        MIC["getUserMedia<br/>echoCancellation, noiseSuppression"] --> WL["AudioWorklet<br/>48 kHz → 16 kHz, Int16<br/>100 ms frames"]
        PLAYER["Web Audio player<br/>stops on barge_in"]
    end

    subgraph Server["/api/voice/ws (FastAPI)"]
        CLK["ArrivalClock<br/>audio time → wall time"]
        SESS["ASR session<br/>(backend, see table)"]
        CONV["VoiceConversation<br/>history ≤ 6 turns<br/>≤ 1 active turn"]
        PIPE["iter_pipeline_events<br/>RAG → segments → TTS workers<br/>(same code as §3, in a thread)"]
        CANCEL(("cancel<br/>Event"))
    end

    WL -->|"binary PCM s16le"| CLK --> SESS
    SESS -->|"partial / final<br/>+ lag_ms"| CONV
    CONV -->|"final → new turn"| PIPE
    PIPE -->|"rag_delta, tts_chunk, timing, done<br/>(tagged turn_id)"| PLAYER
    CONV -->|"partial while a turn is active → barge_in"| CANCEL
    CANCEL -.->|"stop RAG thread + TTS workers"| PIPE
```

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser
    participant S as /api/voice/ws
    participant A as ASR session
    participant P as RAG→TTS pipeline (thread)
    B->>S: {"type":"start", sample_rate:16000, workspace_id, ...}
    S-->>B: ready {backend}
    loop every 100 ms
        B->>S: PCM frame
        S->>A: accept(samples)  [threadpool]
        A-->>S: partial "thời hạn nộp…"
        S-->>B: partial (lag_ms)
    end
    Note over A: 0.5 s of silence → endpoint
    A-->>S: final "thời hạn nộp báo cáo là ngày bao nhiêu"
    S-->>B: final, turn_start {turn_id: 1}
    S->>P: start turn (request_t0 = when the last speech audio arrived)
    P-->>B: rag_delta …, tts_chunk (seg 0), tts_chunk (seg 1) …
    B->>S: user speaks again (PCM)
    A-->>S: partial "khoan đã…"
    S-->>B: barge_in {turn_id: 1}
    S->>P: cancel.set()
    P-->>S: done {cancelled: true}  (not added to history)
    Note over B: stops playback immediately
```

### Two ASR backends

| `RAG_TTS_STREAMING_ASR_BACKEND` | How it works | Cost | When to use |
|---|---|---|---|
| **`vad_offline`** (default) | Silero VAD (`sherpa-onnx`) segments the audio. Each closed segment goes to the same offline Zipformer as upload mode, so the **final transcript is identical to offline decoding**. Partials re-decode the open segment every 0.6 s of audio (on the audio clock, so results do not depend on network jitter). | Each partial re-decodes the whole open segment, so partial cost grows with utterance length (quadratic overall); `RAG_TTS_STREAMING_PARTIAL_MAX_WINDOW_S` (10 s) caps it. End-of-utterance latency = VAD silence hangover + one decode. | The Vietnamese Zipformer checkpoints I could find (`hynt/Zipformer-30M-RNNT-6000h`, sherpa `zipformer-vi-2025-04-20`) are **offline** (full-context) models, so this is the backend that works today. |
| **`online`** | `sherpa_onnx.OnlineRecognizer.from_transducer` with a *streaming* (chunked, causal-attention) Zipformer. Decodes incrementally with constant work per chunk; end of utterance comes from the transducer's own endpoint rules (`rule1` 2.4 s silence with nothing decoded, `rule2` 0.8 s trailing silence after text, `rule3` 20 s max). | Limited right context usually costs some WER compared with a full-context model of the same size. | Needs a streaming checkpoint in `RAG_TTS_ONLINE_ASR_DIR`. Training or fine-tuning a Vietnamese streaming Zipformer is on the roadmap. |

Both backends implement the same session interface (`accept(samples) → events`, `finish() → events`), so the WebSocket layer, the tests and the client do not depend on which one is used.

### Latency, measured

`scripts/stream_asr_client.py` streams wav files at real-time speed (paced by the audio clock), then reports how long the server took to send the transcript after the speech ended. Setup: Apple M1 CPU, `vad_offline` backend, Zipformer-30M int8 with 4 threads, Silero VAD. Inputs: 2 Vietnamese questions (2.6 s and 4.8 s of speech).

| VAD min silence | end of speech → final transcript (p50, server `lag_ms`) | same, measured by the client | decode time of the final |
|---|---|---|---|
| 0.3 s | 375 ms | 379 ms | 55–69 ms |
| **0.5 s** (default) | **562 ms** | **565 ms** | 47–52 ms |
| 0.8 s | 867 ms | 870 ms | 39–67 ms |

- End-of-turn latency is roughly *VAD silence + 60 ms*. The silence threshold is the main control, and ASR decode is a small part of it.
- In upload mode the clock only starts once the file has been uploaded and decoded in full. Here the transcript is ready about 0.56 s after the user stops talking. The RAG → TTS stage then starts with `request_t0` set to the moment the last speech audio arrived, so `e2e_first_audio_ms` covers the whole wait the user experiences.
- In all three runs the final transcripts matched offline decoding word for word. The first partial arrived after about 0.85–0.95 s: the VAD needs about 0.25 s of speech, then partials are produced every 0.6 s.
- **Limits of this measurement.** The audio is clean synthetic speech (macOS `say`) with no pauses inside the sentence. So it measures the mechanics, not accuracy. It also cannot measure the cost of a short silence threshold: in real speech, 0.3 s will split a user who pauses to think. Picking the threshold properly needs real conversational audio, scored on both latency and false endpoints. That evaluation is not done yet.

`lag_ms` = time the event was sent − time the audio at the event's `end_s` reached the server (`ArrivalClock`). It leaves out network delay and the browser's capture buffer.

### Barge-in and its failure modes

- **Rule:** if a turn is active and `barge_in` is on, any partial from the user cancels it. The server sets the turn's `cancel` event: the RAG thread stops reading, the TTS workers drain, `done {cancelled: true}` is sent, and the cancelled answer is not added to history. The client stops playback as soon as it receives `barge_in`.
- **False barge-in from the assistant's own voice.** If the answer plays through speakers, the mic hears it. The browser's `echoCancellation` handles most of it, but not all. Possible fixes, cheapest first: headphones; require N ms of speech or k characters before cancelling; server-side AEC that uses the played TTS audio as reference; or a speaker-verification gate that ignores audio matching the TTS voice (this reuses the ReDimNet embedder from the speaker-identification project).
- **Short backchannels** ("ừ", "vâng") cancel the answer too. Fixing that needs a backchannel or intent filter, which is not implemented.

### Concurrency

- **ASR work.** Decoding is CPU-bound. `session.accept()` runs in the threadpool, so one slow decode does not stall other sockets.
- **The pipeline.** It is the same thread-based code as upload mode (§3). It is wrapped as a generator, and a pump thread feeds it into an `asyncio.Queue`.
- **Sending.** The receive loop (ASR events) and the turn task (pipeline events) write to the same socket. A `Sender` with an `asyncio.Lock` makes sure only one send runs at a time.
- **Turns.** A connection has at most one active turn. A new final arriving during a turn first cancels and waits for the previous one.

---

## 5. What is measured

Every stage emits a `timing` event; the final `done` event carries a summary.

| Timing | Clock starts | Ends | Notes |
|---|---|---|---|
| `asr_ms`, `asr_rtf` | ASR call | transcript ready | `rtf = decode_s / audio_s`, from `asr_done` |
| `rag_first_delta_ms` | `t0` (after ASR) | first LLM token | dominated by retrieval + LLM prefill |
| `first_segment_ms` | `t0` | first segment queued | aggregator wait |
| `first_audio_ms` | `t0` | first `tts_chunk` released | RAG + first-segment synthesis |
| **`e2e_first_audio_ms`** | **request arrival** | first `tts_chunk` released | upload parse + ASR + RAG + TTS: the user-facing number on the server side |
| `tts_done_ms`, `total_ms` | `t0` | stream end | |
| per segment `duration_ms`, `rtf` | segment synthesis | | TTS real-time factor |

The user-facing number ("end of speech → first audio") is `e2e_first_audio_ms` + network + browser decode. Recording time is not included, because the audio is uploaded only after the user stops recording.

`scripts/bench_latency.py` replays audio files against a running server and reports p50 / p95 / min / max for each metric, for each worker count, including a cold-start run:

```bash
python scripts/bench_latency.py --audio samples/*.wav --runs 5 --warmup 1 --workers 1 2 3 \
    --hardware "GPU model, CPU model"
```

---

## 6. Design decisions and trade-offs

| Decision | Alternative | Why | Cost |
|---|---|---|---|
| Upload mode: offline ASR on the finished utterance | Streaming ASR | Simple and accurate; utterances are short questions | Adds upload + ASR time after the user stops; no barge-in (real-time mode in §4 removes both) |
| Real-time default: VAD + offline model (pseudo-streaming) | True streaming transducer | Only offline Vietnamese Zipformer checkpoints are available; finals are exactly the offline transcript | Partial cost grows with utterance length; endpoint latency ≈ VAD silence + decode |
| WebSocket + binary PCM16 for real-time mode | SSE upload / Opus frames | Needs a client → server audio channel; PCM keeps the server free of codec work | ~256 kbit/s upstream (Opus would be ~10× smaller) |
| ASR on CPU (int8) | GPU ASR | GPU is the scarce resource (LLM + TTS) | CPU-bound; must not run on the event loop |
| Segment-level TTS | Whole-answer TTS / token-level | Whole answer = seconds of silence; per-token = choppy prosody | First audio waits for the whole first segment |
| Short first segment (comma allowed, 12–80 chars) | Same rules for all segments | Time-to-first-audio is dominated by the first segment's synthesis | First phrase can be a little shorter than natural |
| Punctuation only counts when followed by whitespace | Cut at any `.` | Vietnamese writes `1.000.000`; a token boundary after `1.` must not split the number | Waits for one more token at sentence ends |
| Bounded segment queue (16) | Unbounded | Back-pressure: a fast LLM cannot build up unbounded pending TTS work | RAG thread can block (polls `stop_flag`) |
| SSE + base64 WAV (upload mode) | WebSocket + binary PCM/Opus | Simple, debuggable, HTTP-friendly | ~33% base64 overhead; no client → server audio channel |
| Threads, not asyncio, for workers | asyncio tasks | TTS/RAG clients are blocking libraries | GIL contention at high worker counts |

---

## 7. Known limitations and roadmap

1. **A real streaming Vietnamese Zipformer.** Fine-tune a chunked (causal) Zipformer so the `online` backend has a checkpoint; compare WER and end-of-turn latency with `vad_offline` on the same audio.
2. **Echo-robust barge-in and a tuned endpointer.** Evaluate false barge-ins and false endpoints on real conversational audio; add a speech-duration gate, then AEC or a TTS-voice rejection gate (§4).
3. **Sub-segment audio streaming.** Stream codec frames as they are decoded instead of whole-segment WAVs (`chunk_index` > 0).
4. **Batched TTS server.** One process that batches segments from all requests, instead of N threads per request sharing one model.
5. **ASR text for RAG.** Transcripts are lower-case with no punctuation. Add punctuation restoration and inverse text normalization (numbers, dates, English terms) before retrieval.
6. **Evaluation.** In-domain WER/CER for ASR, and end-to-end task success (was the spoken answer correct?), not only latency.

---

## Changes since the ATIN version

| Change | Problem it fixes | Where |
|---|---|---|
| ASR runs in a threadpool, upload read is async | Synchronous ASR inside `async def` blocked the event loop: every other request and every in-flight SSE stream froze during ASR | `api/routers/pipeline_stream.py` |
| TTS runtime and voice resolved once, before threads start | If TTS init failed, workers exited, `segment_q` filled up, and the RAG thread waited until the client disconnected | `services/streaming_pipeline_custom.py` |
| `OrderedResultBuffer` extracted, unit-tested | Ordering logic was buried in a closure | `services/ordered_buffer.py` |
| First-segment fast path | Time-to-first-audio waited for a full 20–160-char sentence | `services/streaming_text_aggregator.py` |
| Punctuation requires following whitespace | `1.000.000` could be split across a token boundary | same |
| End-to-end clock (`request_t0`) + ASR RTF + per-segment TTS RTF | The old clock started after ASR, so "first audio" understated what the user waits for | router + pipeline |
| `scripts/bench_latency.py` | Latency was quoted from manual runs with no record | `scripts/` |
| Tests with fake RAG/TTS (ordering with 1/2/4 workers, e2e clock, init-failure no-hang) | No tests | `tests/` |
| Real-time mode: `/api/asr/stream`, `/api/voice/ws`, `/ui/live` | The user had to press stop and wait for upload + ASR, and could not interrupt | `api/routers/realtime.py`, `services/streaming_asr/`, `web/static/live.js` |
| Barge-in: a `cancel` event that runs through the pipeline | No way to stop an answer that was already playing | `StreamContext.cancel`, `iter_pipeline_events` |
| Pipeline split into `iter_pipeline_events` (plain events) plus an SSE wrapper | The pipeline could only be consumed as SSE | `services/streaming_pipeline_custom.py` |
| `scripts/stream_asr_client.py` | No measurement of end-of-speech → transcript latency | `scripts/` |
| `TemplateResponse(request, name, ...)` | `/ui` returned 500 on Starlette ≥ 1.0 (old signature removed) | `api/app.py` |
| `scripts/fake_rag_server.py` + documented RAG contract; `RAG_TTS_PRELOAD_TTS=0` | The app could only run next to the original RAG service, and could not start at all without VieNeu-TTS | `scripts/`, `core/settings.py`, `README.md` |
