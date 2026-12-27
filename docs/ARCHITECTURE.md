# RAG-TTS — Architecture

A Vietnamese voice assistant: the user speaks, the system answers from a set of documents, and speaks the answer back. The answer starts playing while the LLM is still generating.

`rag_tts_app/` is the **voice layer**. The document RAG service (ingestion, retrieval, LangGraph workflow, LLM calls) runs as a separate process it talks to over HTTP/SSE. Its code was built by the team at ATIN and is bundled in `chunking/`, with the changes listed [at the end](#changes-to-the-bundled-rag-service-chunking).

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
        TTS["TTS worker pool (N)<br/>VieNeu-TTS, streams ~0.3 s pieces"]
        ORD["OrderedStreamBuffer<br/>pieces in segment order"]
        SSE["SSE emitter"]
    end

    subgraph RAG["RAG service (separate process, team-built, chunking/)"]
        RET["retrieval<br/>BM25 + dense, RRF<br/>(reranker optional, off in the demo)"]
        LLM["LLM (vLLM or Ollama)<br/>streams tokens"]
    end

    UP --> ASR -->|transcript| RAG
    RET --> LLM
    LLM -->|SSE deltas| AGG --> Q --> TTS --> ORD --> SSE -->|tts_chunk: base64 WAV| PLAY
```

| Component | Model / tech | Where it runs | Why this choice |
|---|---|---|---|
| ASR | `hynt/Zipformer-30M-RNNT-6000h`: Zipformer encoder + pruned RNN-Transducer, ~30M params, trained on ~6,000 h of Vietnamese; int8 ONNX through `sherpa-onnx` `OfflineRecognizer` | **CPU**, 1 thread | Small enough to run on CPU (RTF is reported per request in `asr_done`), which keeps the GPU free for the LLM. One thread, not four: after each decode ONNX Runtime's worker threads spin-wait for about a second, which slowed the RAG service's CPU embedder 6x (§8). A transducer has an internal label-dependent predictor, so it does not need an external LM the way CTC does. |
| RAG | separate service: `/chat?stream=true` (bundled in `chunking/`) | LLM on GPU (vLLM at ATIN, Ollama in the local demo); embedder on CPU | Built by the RAG team; the voice layer is only a client of its HTTP API. |
| Segmenter | `StreamingTextAggregator` | CPU | TTS needs whole phrases: too short sounds choppy, too long delays the first audio. |
| TTS | VieNeu-TTS. Default `RAG_TTS_MODE=auto` = **v3turbo** (PyTorch on GPU, ONNX on CPU; 48 kHz; `infer_stream()` yields ~0.3 s pieces). `RAG_TTS_MODE=fast` = the ATIN engine: LM backbone (`pnnbao-ump/VieNeu-TTS`) on LMDeploy generates neural-codec tokens, `neuphonic/distill-neucodec` decodes them. Preset voices are cached. | v3turbo on **CPU** in the 8 GB demo (RTF ≈ 0.3; the GPU is left to the 7B LLM). GPU when there is room. | Natural Vietnamese prosody, but autoregressive, so it is slow per character. That is the bottleneck this design works around. |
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
        W->>O: (k, piece j) as each ~0.3 s piece is generated
    end
    O-->>S: pieces of the oldest unfinished segment at once; later segments when it closes
    S-->>B: event: tts_chunk (segment k, chunk_index j)
    Note over B: first audio plays (first_audio_ms / e2e_first_audio_ms)
    S-->>B: event: done {timings, counters}
```

---

## 3. Inside the streaming stage: threads and queues

```mermaid
flowchart TB
    subgraph request["one SSE request = one generator + 2+N worker threads"]
        RW["rag_worker thread<br/>reads RAG SSE<br/>feeds aggregator"]
        SQ[("segment_q<br/>maxsize=16<br/>back-pressure")]
        T1["tts_worker 0"]
        T2["tts_worker 1"]
        TN["tts_worker N-1"]
        RQ[("result_q<br/>(item | close, segment_id, event)")]
        CO["coordinator thread<br/>OrderedStreamBuffer"]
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

**Shutdown protocol.** When the RAG stream ends, `rag_worker` puts one `None` per worker on `segment_q`. Each worker exits and puts `None` on `result_q`. The coordinator stops after it has counted N of them. The generator stops once every thread has exited and `event_q` is empty. If the client disconnects, the generator's `finally` sets `stop_flag`, and every blocking queue `put`/`get` polls that flag every 100 ms, so no thread stays blocked on a queue. The exception is the RAG reader: it checks the flag only when a token arrives, so if the client leaves before the first token it can stay in the HTTP read for up to the read timeout (40 s). It is a daemon thread, and the generator waits at most 1 s for it.

**Why ordering is needed.** With N workers, segment 2 (short) can finish before segment 1 (long). The browser schedules audio in arrival order, so without re-sequencing the answer would be spoken out of order. Each worker now streams a segment as pieces (`infer_stream`), so the buffer works per piece: `OrderedStreamBuffer.push(segment_id, event)` passes events of the segment currently being played straight through and holds events of later segments; `close(segment_id)` marks a segment finished and flushes whatever the next segment has already produced. A failed segment still closes, so one failure cannot block the sequence. `RAG_TTS_STREAM_TTS=0` returns to one `infer()` per segment (the older `OrderedResultBuffer` behaviour). In the browser, chunks are decoded one at a time through a promise chain, because `decodeAudioData` is asynchronous and short pieces could otherwise be scheduled out of order.

**Why 2 workers beat 1, and 3+ do not help** (measured with the GPU engine at ATIN). One segment's synthesis does not use the whole machine: autoregressive token generation on the GPU alternates with CPU work (codec decode, WAV encode, base64, Python overhead). A second worker fills those gaps. With 3 or more, workers contend for the same GPU and runtime (the backbone is configured with `memory_util=0.3` and `max_batch_size=4`) and for the GIL, so each segment gets slower and the *first* segment, which is what the user waits for, gets slower too. The structural fix is a single batched TTS server instead of threads sharing one model (see §6).

---

## 4. Real-time mode: streaming ASR over WebSocket (`/ui/live`)

Upload mode (§1–3) has three costs: the user has to press stop, ASR starts only after the whole file arrives, and the user cannot interrupt the answer. Real-time mode keeps the same RAG → TTS pipeline but replaces the front end: the browser streams microphone audio over one WebSocket, the server transcribes while the user is speaking, an endpointer decides when the user has finished, and speaking during the answer interrupts it (barge-in).

```mermaid
flowchart LR
    subgraph Browser["Browser (/ui/live)"]
        MIC["getUserMedia<br/>echoCancellation, noiseSuppression"] --> WL["AudioWorklet<br/>48 kHz → 16 kHz, Int16<br/>100 ms frames"]
        PLAYER["Web Audio player<br/>stops on barge_in, or on the<br/>first partial while playing"]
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
| **`vad_offline`** (default) | Silero VAD (`sherpa-onnx`) segments the audio. Each closed segment goes to the same offline Zipformer as upload mode, with 0.3 s of audio added before it. This is **pseudo-streaming**: the model itself is not a streaming model. Partials re-decode the open segment every 0.6 s of audio (on the audio clock, so results do not depend on network jitter). | Each partial re-decodes the whole open segment, so partial cost grows with utterance length (quadratic overall); `RAG_TTS_PARTIAL_MAX_WINDOW_S` (10 s) caps it. End-of-utterance latency = VAD silence hangover + one decode. | The Vietnamese Zipformer checkpoints I could find (`hynt/Zipformer-30M-RNNT-6000h`, sherpa `zipformer-vi-2025-04-20`) are **offline** (full-context) models, so this is the backend that works today. |
| **`online`** | `sherpa_onnx.OnlineRecognizer.from_transducer` with a *streaming* (chunked, causal-attention) Zipformer. Decodes incrementally with constant work per chunk; end of utterance comes from the transducer's own endpoint rules (`rule1` 2.4 s silence with nothing decoded, `rule2` 0.8 s trailing silence after text, `rule3` 20 s max). | Limited right context usually costs some WER compared with a full-context model of the same size. | Needs a streaming checkpoint in `RAG_TTS_ONLINE_ASR_DIR`. Training or fine-tuning a Vietnamese streaming Zipformer is on the roadmap. |

Both backends implement the same session interface (`accept(samples) → events`, `finish() → events`), so the WebSocket layer, the tests and the client do not depend on which one is used.

### Latency, measured

Setup: Windows 11, i7-12700K, `vad_offline` backend, Zipformer-30M int8 with 1 thread per decode, Silero VAD with 0.5 s of silence. VIVOS test utterances (read speech, human voices) followed by silence, sent to `/api/asr/stream` in 100 ms frames at real-time speed by several simultaneous clients. ASR only: no RAG, LLM or TTS running.

| simultaneous speakers | decode of the final p50 / p95 | end of speech → final transcript p50 / p95 / p99 | server CPU cores |
|---|---|---|---|
| 8 | 42 / 62 ms | 575 / 734 / 772 ms | 0.4 |
| 64 | 45 / 69 ms | 586 / 738 / 791 ms | 2.6 |
| 96 | 49 / 76 ms | 596 / 743 / 789 ms | 4.1 |
| 128 | 52 / 76 ms | 671 / 1033 / 1189 ms | 5.4 |

"End of speech" is the last 20 ms frame within 35 dB of the loudest one. With a stricter 25 dB reference the same runs give 678 / 770 ms at 8 speakers, so quote **p50 0.6-0.7 s and p95 about 0.75 s**.

- **About 90% of that wait is endpointing** (0.5 s of silence plus framing), not decoding. A model twice as fast would save about 20 ms.
- The first partial arrives about 0.9 s after speech starts (p95 1.5 s): the VAD needs about 0.25 s of speech, and the first partial needs 0.6 s of audio. Partials then refresh every ~0.6 s.
- Offline decoding of the same 760 files: RTF 0.014 with 1 thread, 0.009 with 4.
- At 128 speakers decode time does not grow but the tail does, so requests are queueing. The machine is at 33% CPU; the cause has not been profiled.

**Choosing the silence length.** Share of utterances cut into two or more pieces:

| silence | read sentences (VIVOS, 760) | spontaneous speech (500 clips) |
|---|---|---|
| 0.2 s | 12.0% | 57.0% |
| 0.3 s | 6.7% | 39.6% |
| **0.5 s** (default) | 1.7% | 16.6% |
| 0.8 s | 0.5% | 5.0% |

WER barely changes between these settings, because the pieces are joined again when scoring. The damage is an incomplete question sent to the LLM. To limit it, speech that resumes within 1.5 s (`continuation_gap_s`) while the previous turn is still running, or after the server interrupted it, is joined to the previous question.

**The final is not always identical to offline decoding.** The model is the same, but the VAD cuts the audio first and can drop a soft first word. WER without and with the VAD: VIVOS 4.67% → 4.90%; FLEURS 6.6% → 9.6%, reduced to 8.6% by adding 0.3 s of audio before each segment (pre-roll). Quiet and telephone audio lose more (§9).

**Limits of this measurement.** Clean read speech, digital silence after the sentence, localhost, one machine. In babble noise the VAD kept the utterance open about 3.7 s longer.

`scripts/stream_asr_client.py` runs the single-client version of this test. `lag_ms` = time the event was sent − time the audio at the event's `end_s` reached the server (`ArrivalClock`). It leaves out network delay and the browser's capture buffer.

### Barge-in and its failure modes

- **Rule:** if a turn is active and `barge_in` is on, any partial from the user cancels it. The server sets the turn's `cancel` event: the RAG thread stops reading, the TTS workers drain, `done {cancelled: true}` is sent, and the cancelled answer is not added to history. The client stops playback as soon as it receives `barge_in`.
- **Speech after the server has finished.** TTS runs about 3-4x faster than real time, so the server finishes generating well before playback ends (median 0.4-5.8 s after the first sound, for answers of 2-21 s). From then on there is no turn to cancel and the server sends no `barge_in`. `live.js` therefore also stops playback itself on the first `partial` while audio is playing. Checked in Chrome against the running demo, with the question spoken after the server had finished: the old answer stopped 0.9 s after the user started to speak, together with the first partial; before this change it kept playing until the next `turn_start`, 2.3 s in this test with a 1.8 s question. Three limits remain: the server does not know that this answer was cut, so the full text stays in the history; for the same reason, speech that resumes within 1.5 s is not joined to the previous question; and a leak of the speaker into the mic can now stop an answer at any time during playback, not only while it is generated.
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
| Real-time default: VAD + offline model (pseudo-streaming) | True streaming transducer | I found only offline Vietnamese Zipformer checkpoints; same model and full context as upload mode | Partial cost grows with utterance length; latency ≈ VAD silence + decode; the VAD can cut soft speech (§4) |
| WebSocket + binary PCM16 for real-time mode | SSE upload / Opus frames | Needs a client → server audio channel; PCM keeps the server free of codec work | ~256 kbit/s upstream (Opus would be ~10× smaller) |
| ASR on CPU (int8) | GPU ASR, FP32 weights | GPU is the scarce resource (the LLM); INT8 has the same WER and needs a quarter less time than FP32 (§9) | CPU-bound; must not run on the event loop |
| TTS on CPU in the 8 GB demo | TTS on the GPU | Qwen2.5-7B Q4 and TTS together overflowed 8 GB: first audio 31-60 s, against 4-6 s with TTS on CPU | RTF ≈ 0.3 instead of ≈ 0.13 |
| No reranker in the demo | Cross-encoder reranker | On a 158-question test set hybrid retrieval already had the right chunk in the top 5 every time; the reranker did not improve it and cost ~3.7 s on CPU | Questions that share few words with the documents may need one |
| Segment-level TTS, streamed in ~0.3 s pieces | Whole-answer TTS / token-level | Whole answer = seconds of silence; per-token = choppy prosody | The LLM still has to finish the first segment's text |
| Short first segment (comma allowed, 12–80 chars) | Same rules for all segments | The first sound waits until the LLM has written the first segment | First phrase can be a little shorter than natural |
| Punctuation only counts when followed by whitespace | Cut at any `.` | Vietnamese writes `1.000.000`; a token boundary after `1.` must not split the number | Waits for one more token at sentence ends |
| Bounded segment queue (16) | Unbounded | Back-pressure: a fast LLM cannot build up unbounded pending TTS work | RAG thread can block (polls `stop_flag`) |
| SSE + base64 WAV (upload mode) | WebSocket + binary PCM/Opus | Simple, debuggable, HTTP-friendly | ~33% base64 overhead; no client → server audio channel |
| Threads, not asyncio, for workers | asyncio tasks | TTS/RAG clients are blocking libraries | GIL contention at high worker counts |

---

## 7. Known limitations and roadmap

1. **A real streaming Vietnamese Zipformer.** Fine-tune a chunked (causal) Zipformer so the `online` backend has a checkpoint; compare WER and end-of-turn latency with `vad_offline` on the same audio.
2. **Echo-robust barge-in and a noise-robust endpointer.** The silence setting was compared on real audio (§4), but endpointing in babble noise is slow and false barge-ins have not been measured. Level normalization before the VAD would help quiet and telephone audio. Add a speech-duration gate, then AEC or a TTS-voice rejection gate (§4).
3. **More hardware for the remaining ~1-2 s.** The LLM's prefill and first token (0.5-1.5 s for a ~1.5k-token prompt on an RTX 2070) and the CPU embedder are what is left (§8). A larger GPU would let the embedder and TTS move to the GPU and shorten prefill.
4. **Batched TTS server.** One process that batches segments from all requests, instead of N threads per request sharing one model.
5. **ASR text for RAG.** Transcripts are lower-case with no punctuation. Add punctuation restoration and inverse text normalization (numbers, dates, English terms) before retrieval.
6. **Answer quality.** The 7B LLM is the weakest stage (§9): wrong rules picked for everyday questions, and misheard words repeated in the answer. The second try fixes most wrong refusals but costs about 5 s to the first sound. A larger model is the next thing to try.
7. **Model license.** The Zipformer checkpoint is CC-BY-NC-ND: research and demo use only.

---

## 8. Latency engineering (measured)

Local demo: RTX 2070 8 GB, i7-12700K, Qwen2.5-7B Q4 on Ollama, bge-m3 embedder on CPU, VieNeu v3turbo on CPU, a public legal document (Labour Code, 229 chunks), spoken questions sent to `/api/pipeline/stt-rag-tts/stream`. "First audio" = request arrival to the first `tts_chunk`.

| Step | First audio | What changed |
|---|---|---|
| before | 3.7-6.4 s | the first segment was synthesized in full (`infer`) before any audio |
| TTS piece streaming | 2.85-4.34 s | `infer_stream`: first piece after 0.14-0.16 s instead of 0.55-1.41 s |
| 3 context chunks instead of 5 (`TEXT_TOP_K`) | 2.12-2.94 s | prompt 1.3-2.2k -> 0.9-1.5k tokens, prefill -0.2-0.45 s; 11/12 test answers still correct, same as with 5 |
| ASR 1 thread instead of 4 | **0.92-2.25 s** (6 new questions, no prompt cache) | no ONNX Runtime spin-wait while the RAG service embeds the question |

How the last one was found: the RAG log showed 0.7-0.9 s for the retrieval step inside voice requests, but 0.12-0.36 s for the same questions sent straight to the RAG API. A sampling profiler (py-spy) put the time inside the embedder's forward pass, so the model itself was slow, not waiting. Per-process CPU sampling showed this server at ~400% CPU for ~0.9 s right after a 37 ms ASR decode, while all its Python threads were idle: native threads. A standalone test confirmed it: after one 41 ms decode with 4 threads, the process burns 2.5 cores for the next second (ONNX Runtime worker threads spin-wait for new work); with 1 thread the decode takes 62 ms and nothing spins. The spin overlapped exactly with the embedding of the question in the other process.

A later, larger test gave a median of **1.27 s** and a p90 of 1.70 s for short questions that had not been asked before (n = 46). Repeated questions are faster (median 0.83 s, n = 627) because Ollama reuses the cached prompt, so they should not be quoted as the first-audio latency.

Where the remaining time goes: retrieval 0.05-0.4 s, LLM prefill + first token 0.5-1.5 s, first segment text 0.2-0.5 s, first TTS piece ~0.15 s.

**Windows efficiency mode (EcoQoS).** Windows 11 sometimes throttles background processes. Forcing that mode on both servers raised first audio from 0.87 s to 1.67 s (median of 6 repeated questions) and made 4 ASR threads slower than 1. When running the servers in the background on Windows, turn it off for them with `SetProcessInformation(ProcessPowerThrottling)`.

---

## 9. Accuracy and robustness (measured)

Same machine as §8. Normalized WER, numbers read out as words on both sides.

**ASR (Zipformer-30M, greedy, whole file)**

| Data | utterances | WER |
|---|---|---|
| VIVOS, clean read speech | 760 | 4.7% |
| Common Voice, crowd-sourced microphones | 1,274 | 4.3% |
| FLEURS, read sentences | 857 | 6.6% |
| ViMD, TV from 63 provinces | 2,026 | 7.4% (North 6.4, South 7.0, Central 8.9) |
| VietMed, spontaneous medical speech, 8 kHz | 3,437 | 13.0% |

- The model card lists FLEURS and VietMed among the training sources, so those two may be optimistic.
- On FLEURS, ordinary Vietnamese words have a 2.3% error rate; foreign words and loanwords about 70%. Hotwords fix known terms only.
- Stationary noise (office, bus, kitchen) is almost harmless even at 0 dB SNR. Babble (15-17%) and a distant microphone (16%) are not. These conditions were simulated.
- Through the live VAD, simulated telephone audio goes from 7.1% to 29.9% (25.9% with pre-roll): many quiet or narrow-band utterances never open a segment.

**INT8 against the original weights.** The publisher provides the PyTorch checkpoint and two ONNX exports of it, FP32 and INT8 (dynamic quantization: the weights of the encoder's matrix multiplications become 8-bit integers, the convolutions stay FP32). All three on the same audio, with the same greedy search and the same 30 s cutting:

| | PyTorch | ONNX FP32 | **ONNX INT8** (used here) |
|---|---|---|---|
| WER, VIVOS (7,722 words) | 4.60% | 4.61% | 4.69% |
| WER, VietMed, 81 long pieces (35,920 words) | 10.57% | 10.57% | 10.59% |
| WER, Vietnamese with English terms, ViMedCSS (43,411 words) | 19.94% | 20.00% | 20.04% |
| WER, all sets, also noise and simulated talks (94,731 words) | 14.10% | 14.13% | 14.17% |
| 10 s clip, one CPU thread | 230 ms | 207 ms | **151 ms** |
| memory of the loaded model | 168 MB | 144 MB | **84 MB** |
| size of the files | 107 MB | 101 MB | **30 MB** |

INT8 minus FP32 is +0.04 points of WER (95% range -0.03 to +0.10). These WERs were measured with four threads; with one thread, as used here, INT8 gives 14.15% (+0.01, -0.05 to +0.08). The export to ONNX alone makes it only about 9% faster; the rest comes from INT8. The model runs on the CPU because the LLM needs the GPU, not because the device is small.

**Whole pipeline (public Labour Code document, spoken questions)**

| Test | Result |
|---|---|
| 12 questions × 25 synthetic voices | 297 of 300 answered correctly |
| 24 runs in each of 14 conditions (clean + 13 simulated noise/codec) | 22-23 of 24 correct in every condition |
| Right article in the top 3 | 583 of 583, including 23 misheard transcripts |
| 42 new questions in everyday words, 32 answerable from the law and 10 not (sent as text, run once) | without → with the second try after a refusal: right 13 → 21, incomplete 2 → 3, wrong 6 → 7, refused 11 → 1 of 32; the 10 others refused both times |
| Long real questions from the web (sent as text) | 57% of answerable runs correct → 71% after adding the question rewrite; out-of-scope questions always refused |

**Where it breaks.** Not retrieval but the LLM: one wrong tone mark in the transcript can make it refuse an answerable question, and in 14 of 49 runs with an ASR error it repeated the misheard word aloud. Everyday wording is harder than the law's own words: about one in five of the 32 answers above is wrong, most of them on the first try, for example the rule for monthly pay given to someone paid by the day. The second try does not touch those. The questions and their reference answers were written by an LLM from the law text; two LLM judges graded the answers separately and agreed on all 42.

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
| Barge-in: a `cancel` event that runs through the pipeline | No way to stop an answer that was already playing | `StreamContext.cancel`, `iter_pipeline_events`; `web/static/live.js` for the part already sent |
| Pipeline split into `iter_pipeline_events` (plain events) plus an SSE wrapper | The pipeline could only be consumed as SSE | `services/streaming_pipeline_custom.py` |
| `scripts/stream_asr_client.py` | No measurement of end-of-speech → transcript latency | `scripts/` |
| `TemplateResponse(request, name, ...)` | `/ui` returned 500 on Starlette ≥ 1.0 (old signature removed) | `api/app.py` |
| `scripts/fake_rag_server.py` + documented RAG contract; `RAG_TTS_PRELOAD_TTS=0` | The app could only run next to the original RAG service, and could not start at all without VieNeu-TTS | `scripts/`, `core/settings.py`, `README.md` |
| TTS streams ~0.3 s pieces (`infer_stream`) through `OrderedStreamBuffer`; browser decodes chunks in order | First audio waited for the whole first segment to be synthesized | `services/streaming_pipeline_custom.py`, `services/ordered_buffer.py`, `web/static/live.js` |
| ASR on 1 thread | ONNX Runtime spin after each decode slowed the RAG embedder 6x (§8) | `core/settings.py` |
| ASR hotwords: beam search + sherpa-onnx contextual biasing + canonical spelling | Product names in English were heard as Vietnamese syllables | `services/asr_hotwords.py`, `services/asr_zipformer_service.py` |
| Markdown and image tags stripped before TTS; pronunciation lexicon | TTS read `**`, bullets, table pipes and image ids aloud; unknown all-caps names were spelled letter by letter | `services/speech_text.py` |
| Audio longer than 30 s decoded in pieces, cut at the quietest point | Decoding needed ~50 MB of RAM per second of audio; a few files of 4-6 minutes in parallel exhausted 32 GB | `services/asr_zipformer_service.py` |
| 0.3 s pre-roll before each VAD segment | Silero starts late on soft speech and dropped first words: FLEURS through the VAD 9.6% → 8.6% WER | `services/streaming_asr/vad.py` |
| Silence, noise and empty uploads end with a clear error | Silence was transcribed as "<" and the LLM answered it aloud | `api/routers/pipeline_stream.py`, `services/asr_zipformer_service.py` |
| A question resumed within 1.5 s is joined to its first half | A 0.6-0.8 s pause split one question into two turns | `api/routers/realtime.py` |
| Voice list API and dropdown | Voice ids had to be typed; a wrong id silently fell back to another voice | `api/routers/tts.py`, `web/static/voices.js` |

## Changes to the bundled RAG service (`chunking/`)

The RAG service is the team's code. These are the changes made while running it locally; each one is behind a setting whose code default keeps the original behaviour, unless it was a plain bug. The numbers in §8 and §9 were measured with `RETRIEVAL_MODE=hybrid`, `RERANKER_MODE=none`, `ROUTER_MODE=rules`, `TEXT_TOP_K=3`, `QUERY_REWRITE_MIN_WORDS=25`, not with the code defaults. The second try after a refusal and the small-talk prompt were added later: only the row on everyday words in §9 includes them.

| Change | Problem it fixes | Setting / where |
|---|---|---|
| Real token streaming (`/chat?stream=true` streams LLM deltas) | The stream endpoint ran the whole graph, then split the finished answer into words: first token = full generation time | `app/bot/streaming.py`, `app/core/llm.py` |
| Reranker modes: `bi_encoder` (original) / `cross_encoder` / `none` | The reranker checkpoint was loaded as a bi-encoder, dropping its scoring head; on the test set it pushed the gold chunk out of the top-5 in 113/154 questions | `RERANKER_MODE`, `RERANKER_MAX_SEQ_LENGTH` |
| Hybrid retrieval: BM25 (pyvi words) + dense, fused by RRF k=60 | Dense search missed exact rare terms (product names, codes, abbreviations). Test set Hit@1 80.4% -> 88.0%, Hit@5 98.7% -> 100% | `RETRIEVAL_MODE=hybrid`, `app/services/retrieval/lexical_index.py` |
| Rule router | The LLM router's domain-specific examples sent in-scope questions on other documents to the no-retrieval route, and it cost an LLM call before retrieval | `ROUTER_MODE=rules` |
| Text-RAG prompt without the image directive; chunks in the prompt configurable | Image instructions leaked into spoken answers; fewer chunks = shorter prefill | `RAG_TEXT_TEMPLATE`, `TEXT_TOP_K` |
| Long-question rewrite: questions of at least N words are rewritten by the LLM into one or two short questions, used for retrieval and in the answer prompt | Real callers tell a story before the question; the 7B answer model refused although retrieval had the right article at rank 1. 22 real web questions x 2-3 runs: answerable Labour-Code questions answered correctly 57% -> 71% of runs, wrongly refused 29% -> 12%, out-of-scope still always refused; +0.84 s median (one LLM call) on long questions only | `QUERY_REWRITE_MIN_WORDS` (0 = off; demo 25), `QUERY_REWRITE_KEEP_ORIGINAL` |
| One more try after a refusal: if the answer is the fixed refusal sentence, search again with 8 chunks instead of 3 and ask with a less strict prompt. The first words are held back only while they could still be that sentence | The 7B model refused when the caller's words differed from the law's ("giữ bằng đại học" against "giữ bản chính văn bằng"), or when the right article was just below the top 3. Results in §9. Cost: about 5 s to the first sound (1.8-6.0 s, 8 questions) for a question that needs it, which includes every question the documents do not answer | `REFUSAL_RETRY_PROMPT_ID` (empty = off), `REFUSAL_RETRY_TOP_K`, `REFUSAL_RETRY_MAX_CHARS`, `REFUSAL_TEXT` |
| Own prompt for small talk; the rule router searches when a question follows the greeting | "Xin chào, bạn là ai?" was answered with the refusal sentence, and "Alo, nghỉ phép năm bao nhiêu ngày?" was taken for a greeting | `SMALL_TALK_PROMPT_ID` (empty = off), `ROUTER_MODE=rules` |
| Legal PDF parsing: chapter/article headings, preamble kept, header/footer bands not cut when no repeated header exists, failed image summaries not indexed (DOCX and text PDFs; the scanned-PDF path still stores a placeholder), table detection guarded when camelot is missing | A 86-page law came out as 2 chunks; now 229 chunks covering all 219 articles | `app/utils/text_processing.py`, `app/utils/header_detector.py`, `app/ingestion/` |
