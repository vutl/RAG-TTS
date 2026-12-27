# RAG-TTS

FastAPI application for testing an end-to-end Vietnamese voice pipeline:

```text
Audio input -> ASR -> streaming RAG -> segmented TTS -> streamed audio playback
```

![System architecture: browser, voice server, RAG service and document indexing](docs/images/architecture.png)

Drawn with the settings used for the measurements: hybrid search, 3 chunks in the prompt, rewriting of long questions, 2 TTS workers. The second try after a refused answer was added later. The code defaults are dense search, 5 chunks, no rewriting, no second try and 1 worker.

The app is designed as a thin integration layer around:

- a RAG chat API that supports SSE-style streaming,
- Zipformer ASR through `sherpa-onnx`,
- VieNeu-TTS for Vietnamese speech synthesis,
- a browser UI for recording, upload, live transcript, RAG answer, and streamed TTS playback.

Model weights, generated outputs, logs, and Python caches are intentionally ignored by Git.

**Architecture, threading model, timing definitions and design trade-offs: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).**

> I built the first version of this pipeline at ATIN. This repository is my independent continuation of it; see [Changes since the ATIN version](docs/ARCHITECTURE.md#changes-since-the-atin-version).

## What This App Does

- Accepts microphone recordings or uploaded audio from the UI.
- Runs local ASR and emits `asr_done` as soon as transcription finishes.
- Sends the transcript or typed question to the RAG API with `stream=true`.
- Aggregates RAG deltas into readable text segments.
- Synthesizes each segment with VieNeu-TTS and streams it in pieces of about 0.3 s, so playback starts before the segment is finished.
- Sends the audio to the browser through Server-Sent Events (`/ui`) or a WebSocket (`/ui/live`).
- Supports a custom TTS worker pool for parallel segment synthesis while preserving audio order.

## Repository Layout

```text
RAG-TTS/
├── rag_tts_app/
│   ├── api/
│   │   ├── app.py                   FastAPI app, UI pages (/ui, /ui/live)
│   │   └── routers/
│   │       ├── pipeline_stream.py   SSE: upload → ASR → RAG → TTS
│   │       ├── realtime.py          WebSocket: streaming ASR, voice turns, barge-in
│   │       ├── asr.py, tts.py, rag.py, rag_tts.py
│   ├── core/settings.py             all configuration (env vars)
│   ├── services/
│   │   ├── streaming_pipeline_custom.py   RAG → segments → N TTS workers → ordered output
│   │   ├── streaming_text_aggregator.py   LLM tokens → speakable phrases
│   │   ├── ordered_buffer.py              re-sequencing by segment id
│   │   ├── streaming_asr/                 VAD, ASR sessions (vad_offline / online)
│   │   ├── asr_zipformer_service.py       offline Zipformer (sherpa-onnx), long audio cut into ≤ 30 s pieces
│   │   ├── asr_hotwords.py                domain terms: contextual biasing + canonical spelling
│   │   ├── speech_text.py                 markdown cleanup and pronunciation lexicon before TTS
│   │   └── rag_stream_client.py           client for the RAG service
│   ├── web/                         browser UI (static JS + templates)
│   └── resources/weights/           model cache, downloaded on first run (gitignored)
├── scripts/
│   ├── run.sh                       start the server (reads .env)
│   ├── fake_rag_server.py           stand-in RAG service for testing without one
│   ├── stream_asr_client.py         real-time streaming latency test
│   └── bench_latency.py             end-to-end latency benchmark
├── tests/                           pytest, runs without GPU or weights
├── chunking/                        the RAG service used with this app (own README; documents not included)
├── docs/ARCHITECTURE.md             diagrams, timing definitions, trade-offs
├── pyproject.toml
└── .env.example
```

## Run on a new machine

`rag_tts_app` is the voice layer. It needs three things around it:

| Part | What it is | Where it comes from | Hardware |
|---|---|---|---|
| ASR | `hynt/Zipformer-30M-RNNT-6000h` (+ Silero VAD for live mode) | downloaded automatically on first use | CPU |
| TTS | VieNeu-TTS v3 Turbo by default (`pip install vieneu transformers safetensors`); the original ATIN engine is available as a legacy mode | installed separately (step 2) | v3 Turbo runs on CPU (ONNX, about 3x faster than real time on an i7-12700K) or GPU (~0.5 GB VRAM). If a 7B LLM shares an 8 GB GPU, keep TTS on CPU |
| RAG | any service that implements the [RAG backend contract](#rag-backend-contract) | the bundled [`chunking/`](chunking/README.md) service, your own, or `scripts/fake_rag_server.py` for testing | depends on the LLM |

What works with what:

| You have | You can run |
|---|---|
| this repo only | tests (`pytest`), streaming ASR (`/api/asr/stream`, `/api/asr/transcribe`) with `RAG_TTS_PRELOAD_TTS=0` |
| + VieNeu-TTS | the full voice loop with the fake RAG server (`/ui`, `/ui/live`): speech in, a canned spoken answer out |
| + a real RAG service | real answers from documents |

### 1. Python environment

Use Python 3.10–3.12 (the widest wheel support for PyTorch and the speech libraries).

```bash
git clone https://github.com/vutl/RAG-TTS.git && cd RAG-TTS
python3.11 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -e ".[dev]"
cp .env.example .env
pytest -q                     # should pass without GPU or weights; one real-model test is skipped
```

System packages: **FFmpeg** (decodes browser recordings, which are webm/opus) and **eSpeak NG** (needed by VieNeu-TTS):

```bash
sudo apt install ffmpeg espeak-ng          # Ubuntu / Debian
brew install ffmpeg espeak                 # macOS
```

### 2. VieNeu-TTS

```bash
pip install vieneu transformers safetensors   # v3 Turbo on GPU (PyTorch) or CPU (ONNX)
```

`transformers` and `safetensors` are only needed for the GPU path; CPU runs on ONNX Runtime with the plain `vieneu` install. Keep your CUDA build of `torch`: the `vieneu[cuda]` extra pins an older torch, which on Windows can replace it with a CPU-only build.

Two engines are supported (see `_resolve_profile` in `services/rag_tts_service.py`):

| `RAG_TTS_MODE` | Engine | Notes |
|---|---|---|
| `auto` (default) / `v3turbo` | VieNeu-TTS **v3 Turbo**, 48 kHz | GPU if CUDA is available, else CPU. RTX 2070: 0.3–0.65 s per sentence once warm (RTF ≈ 0.13), 0.5 GB peak VRAM. CPU (i7-12700K): RTF ≈ 0.3, first ~0.3 s piece after about 0.15 s |
| `fast` / `legacy` | VieNeu-TTS v1 backbone on **LMDeploy** + NeuCodec, 24 kHz | **The engine the system ran on at ATIN** (`memory_util=0.3`, `max_batch_size=4`). Newer `vieneu` releases mark it legacy. Needs `pip install lmdeploy "vieneu[legacy]"` and is best run on Linux/WSL (Triton codec, LMDeploy pins its own torch version) |
| `turbo` | legacy v2 Turbo | needs `llama-cpp-python` on CPU |

`RAG_TTS_DEVICE=cpu` forces CPU for v3 Turbo. Use it when the LLM runs on the same small GPU: on 8 GB, Qwen2.5-7B Q4 plus TTS on the GPU overflowed VRAM and first audio took 31–60 s, against 4–6 s with TTS on CPU. If GPU initialisation fails with a CUDA error (e.g. out of memory), the app falls back to v3 Turbo on CPU and reports it in `/api/rag-tts/health` (`init_kwargs.fallback_from`).

> **Note on latency numbers.** The ATIN measurements (2 workers faster than 1, 3+ slower; 4–9 s to first audio) were taken on the legacy `fast` engine. Numbers measured with v3 Turbo are a different engine and should be reported separately.

Instead of installing the package, you can clone VieNeu-TTS and point `VIENEU_SRC` to its `src/` folder.

### 3. A RAG backend

Without access to a real RAG service, start the stand-in. It streams a fixed Vietnamese answer that repeats your question, so you can hear the whole loop work:

```bash
python scripts/fake_rag_server.py --port 1459        # terminal 1
```

`.env` already points to it (`RAG_CHAT_URL=http://127.0.0.1:1459/chat`, `RAG_WORKSPACE_ID=default`).

For real answers from documents, run the RAG service in [`chunking/`](chunking/README.md) instead. It needs a GPU machine with:

- **Qdrant** for vectors: `docker run -p 6333:6333 qdrant/qdrant`
- an **OpenAI-compatible LLM endpoint** (vLLM, or Ollama with e.g. `qwen2.5:7b`), plus a local embedding model and, optionally, a reranker (paths in `chunking/app/core/config.py`)
- your own documents, ingested with `chunking/scripts/ingest.py`. The repository ships no documents.

Configure it from [chunking/README.md](chunking/README.md#2-configuration), start it on port 1459, create a workspace, and put that workspace id in `RAG_WORKSPACE_ID`. The service creates two system prompts, `rag_answer` and `general`. The upload page `/ui` is pre-filled with `t2s`, a prompt for spoken answers (short, no markdown, refuses when the documents have no answer) that is not in this repository: create your own with `POST /system-prompts`, or type `rag_answer` in the UI.

### 4. Start the app

```bash
./scripts/run.sh                                      # terminal 2, reads .env
# or: RAG_TTS_WORKERS=2 python -m uvicorn rag_tts_app.api.app:app --host 127.0.0.1 --port 8050
```

The first start downloads the ASR weights into `rag_tts_app/resources/weights/` and the VieNeu models into the Hugging Face cache, so it takes a while. Later starts are fast. To start without TTS (ASR only), set `RAG_TTS_PRELOAD_TTS=0`.

### 5. Check each part, in this order

```bash
# TTS loaded? Shows the engine (v3turbo, fast, turbo) and device
curl http://127.0.0.1:8050/api/rag-tts/health

# Offline ASR on a file (wav/flac/mp3/m4a/ogg)
curl -F audio=@question.wav http://127.0.0.1:8050/api/asr/transcribe

# Streaming ASR: end-of-speech -> transcript latency
python scripts/stream_asr_client.py --url ws://127.0.0.1:8050/api/asr/stream question.wav

# RAG -> TTS without ASR
curl -N -X POST http://127.0.0.1:8050/api/pipeline/rag-tts/stream \
     -F question="thời hạn nộp báo cáo là ngày bao nhiêu" -F workspace_id=default | head -c 600
```

Then open the UIs:

- `http://127.0.0.1:8050/ui`: record or upload a question, watch transcript, answer and timings, hear the answer.
- `http://127.0.0.1:8050/ui/live`: hands-free mode; talk, pause, listen, and talk over the answer to interrupt it.

The microphone only works on `localhost` or HTTPS (see [Browser Microphone Access](#browser-microphone-access)).

### Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ImportError: VieNeu-TTS is not installed` at startup | Install `vieneu` or set `VIENEU_SRC`; or start with `RAG_TTS_PRELOAD_TTS=0` to run without TTS |
| Upload from the browser fails in ASR | FFmpeg missing: browser recordings (webm/opus) are decoded by the `ffmpeg` command |
| `error` event `No speech recognized in the audio` | Silence, noise or music: the question is not sent to the LLM |
| RAG error `Không tìm thấy system prompt với ID 't2s'` | That prompt does not exist in your RAG service: create it, or use `rag_answer` (see step 3) |
| `RAG rejected request (422): workspace_id or document_ids is required` | Set `RAG_WORKSPACE_ID` (or pick a workspace in the UI) |
| `error` event with `stage: tts_init` | TTS failed to load. The message says why; check `/api/rag-tts/health` |
| Microphone button does nothing | Page not on `localhost`/HTTPS, or mic permission denied |
| Live mode: the answer interrupts itself | Speaker audio leaks into the mic. Use headphones, or untick "Barge-in" on `/ui/live` |
| Live mode cuts you off mid-sentence | Speech that resumes within 1.5 s is joined to the previous question, if its answer was still being generated. If it still happens, raise `RAG_TTS_VAD_MIN_SILENCE_S` (default 0.5) |

## RAG backend contract

Any RAG service works if it implements these endpoints (this is everything `rag_stream_client.py` and `routers/rag.py` use):

```text
POST /chat?stream=true
  body: {"question": str, "history": [[user, assistant], ...],
         "workspace_id": str  and/or  "document_ids": [str], "system_prompt_id": str (optional)}
  response: text/event-stream, one line per token
         data: {"delta": "..."}
         ...
         data: [DONE]            (or data: {"done": true})

POST /chat                       same body, no stream
  response: {"answer": str, "source_documents": [str], "workspace_id": str}

GET /workspaces
  response: [{"workspace_id": str, "name": str}, ...]
```

`scripts/fake_rag_server.py` is a small reference implementation of this contract.

## Configuration

Configuration is read from environment variables in `rag_tts_app/core/settings.py`.
Copy `.env.example` to `.env` for local defaults. `scripts/run.sh` reads `.env`; `python -m uvicorn` does not, so export the variables yourself in that case.

Common variables:

```bash
RAG_CHAT_URL=http://127.0.0.1:1459/chat
RAG_WORKSPACE_ID=default
RAG_SYSTEM_PROMPT_ID=rag_answer

RAG_TTS_OUTPUT_DIR=outputs
RAG_TTS_MODE=auto                    # auto | v3turbo | fast (legacy ATIN engine) | turbo
RAG_TTS_DEVICE=auto
RAG_TTS_WORKERS=2                    # code default is 1; .env.example and run.sh use 2

RAG_TTS_SEGMENT_MAX_CHARS=160
RAG_TTS_SEGMENT_MIN_CHARS=20
RAG_TTS_SEGMENT_IDLE_MS=700
RAG_TTS_FIRST_SEGMENT_MIN_CHARS=12   # first segment may cut at a comma
RAG_TTS_FIRST_SEGMENT_MAX_CHARS=80   # keeps time-to-first-audio low
RAG_TTS_RAG_READ_TIMEOUT=40

RAG_TTS_ASR_MODEL=zipformer
RAG_TTS_ASR_REPO_ID=hynt/Zipformer-30M-RNNT-6000h
RAG_TTS_ASR_WEIGHTS_DIR=rag_tts_app/resources/weights/zipformer
RAG_TTS_ASR_NUM_THREADS=1            # more threads spin ~1 s after each decode and slow the RAG embedder
# RAG_TTS_ASR_HOTWORDS_FILE=...       # one domain term per line: beam search + contextual biasing
# RAG_TTS_PRONUNCIATION_FILE=...      # "written = spoken" per line, for TTS
RAG_TTS_STREAM_TTS=1                 # play each TTS piece as it is generated (0 = whole segment)
RAG_TTS_PRELOAD_ASR=1
RAG_TTS_PRELOAD_TTS=1                # 0 = start without VieNeu-TTS (ASR only)

# Real-time mode (/ui/live, /api/voice/ws, /api/asr/stream)
RAG_TTS_STREAMING_ASR_BACKEND=vad_offline   # or "online" with a streaming checkpoint
RAG_TTS_VAD_MODEL=rag_tts_app/resources/weights/vad/silero_vad.onnx   # downloaded if missing
RAG_TTS_VAD_THRESHOLD=0.5                   # speech probability, not a duration
RAG_TTS_VAD_MIN_SILENCE_S=0.5               # silence that ends an utterance: main latency knob
RAG_TTS_ONLINE_ASR_DIR=rag_tts_app/resources/weights/streaming_zipformer
RAG_TTS_PRELOAD_STREAMING_ASR=0
```

`RAG_TTS_WORKERS=2` lets two TTS workers synthesize different RAG segments in parallel while an ordered emitter keeps playback in the correct segment order.

## Tests

The pipeline logic (segmenting, ordering, shutdown, timing), the WebSocket protocol, barge-in, long and empty audio, hotwords and text cleanup are tested with fake RAG/TTS/ASR, so the tests run on a laptop with no GPU or weights:

```bash
pip install -e ".[dev]"
pytest -q
```

One test runs the real Silero VAD + Zipformer. It is skipped unless `RAG_TTS_TEST_ZIPFORMER_DIR`, `RAG_TTS_TEST_VAD_MODEL` and `RAG_TTS_TEST_WAVS` (comma-separated 16 kHz wav files) are set.

## Latency Benchmark

With the server running:

```bash
python scripts/bench_latency.py --audio samples/*.wav --runs 5 --warmup 1 --workers 1 2 3 --hardware "<gpu>, <cpu>"
```

Writes `outputs/benchmarks/latency_<timestamp>.{json,md}` with p50/p95 for ASR time, ASR RTF, first RAG token, first audio (stage clock and end-to-end clock) and client-observed first audio.

## Real-time Voice Mode (WebSocket)

Open `http://127.0.0.1:8050/ui/live`. This mode is hands-free: the browser streams microphone audio, the server shows partial transcripts while you speak, a turn starts automatically when you stop, and speaking during the answer interrupts it (barge-in). The design and measurements are in [docs/ARCHITECTURE.md §4](docs/ARCHITECTURE.md#4-real-time-mode-streaming-asr-over-websocket-uilive).

Protocol (both endpoints): binary frames are PCM s16le, mono, 16 kHz; control messages and results are JSON text frames.

```text
WS /api/asr/stream   streaming ASR only
  -> {"type":"start","sample_rate":16000}, <PCM frames>, {"type":"stop"}
  <- ready, partial, final {text, start_s, end_s, decode_ms, lag_ms}, done

WS /api/voice/ws     ASR -> RAG -> TTS turns with barge-in
  -> start may also carry workspace_id, document_ids, system_prompt_id, voice_id, tts_workers, barge_in
  <- ASR events, turn_start, rag_delta, tts_chunk, timing, done {cancelled}, barge_in  (tagged turn_id)
```

Measure end-of-speech → transcript latency by streaming wav files at real-time speed:

```bash
python scripts/stream_asr_client.py --url ws://127.0.0.1:8050/api/asr/stream samples/*.wav
```

The default `vad_offline` backend is **pseudo-streaming**: Silero VAD finds the utterance, and the offline Zipformer decodes the open audio again every 0.6 s for partials and once more for the final. It is the default because the Vietnamese Zipformer checkpoints I could find are offline models. To use a true streaming transducer, set `RAG_TTS_STREAMING_ASR_BACKEND=online` and put the streaming checkpoint (`encoder/decoder/joiner*.onnx`, `tokens.txt`) in `RAG_TTS_ONLINE_ASR_DIR`.

> The default ASR checkpoint `hynt/Zipformer-30M-RNNT-6000h` is CC-BY-NC-ND: fine for research and demos, but a commercial deployment needs a checkpoint with a compatible license.

## Browser Microphone Access

Browsers allow microphone access only on secure origins:

- `http://localhost`
- `http://127.0.0.1`
- HTTPS origins

To use the UI from another computer than the server, use one of these:

### SSH Local Port Forward

On the client machine:

```bash
ssh -L 8050:127.0.0.1:8050 <user>@<server-host>
```

Then open on the client browser:

```text
http://localhost:8050/ui
```

### Ngrok HTTPS Tunnel

Keep uvicorn bound to `127.0.0.1`, then run:

```bash
ngrok http http://127.0.0.1:8050
```

Open the HTTPS forwarding URL shown by ngrok:

```text
https://<your-ngrok-domain>/ui
```

## Streaming Endpoints

### Full ASR -> RAG -> TTS Stream

```http
POST /api/pipeline/stt-rag-tts/stream
Content-Type: multipart/form-data
```

Form fields:

- `audio`: uploaded audio file, supports `.wav`, `.flac`, `.mp3`, `.m4a`, `.ogg`, `.webm`, `.weba`, `.mp4` (also accepted by content type, e.g. `audio/aac`, `audio/ogg`)
- `workspace_id`
- `document_ids`
- `system_prompt_id`
- `history`
- `voice_id`
- `max_chars`
- `temperature`
- `timeout`
- `tts_workers`

SSE events include:

- `asr_done`
- `rag_delta`
- `rag_segment`
- `tts_chunk`
- `tts_segment_done`
- `timing`
- `done`
- `error`

### RAG -> TTS Stream

```http
POST /api/pipeline/rag-tts/stream
Content-Type: multipart/form-data
```

Use this when you already have a text question and want to test just the RAG/TTS portion.

### Experimental Pipecat-Style Stream

```http
POST /api/pipeline/rag-tts/pipecat-stream
Content-Type: multipart/form-data
```

This route wraps the same RAG/TTS idea in Pipecat-style frame processors. The custom route is the recommended main path for this app.

## Custom Streaming Pipeline

The main pipeline is implemented in `rag_tts_app/services/streaming_pipeline_custom.py`.

Runtime shape:

```text
RAG worker
  -> RAG deltas
  -> StreamingTextAggregator
  -> segment queue
  -> N TTS workers
  -> ordered result buffer
  -> SSE emitter
  -> browser UI
```

The ordered buffer is important. If worker 2 finishes segment 2 before worker 1 finishes segment 1, the server still emits audio in this order:

```text
segment 0
segment 1
segment 2
...
```

This prevents the browser from speaking sentences out of order.

## TTS Chunk Behavior

Each `tts_chunk` is one piece of a segment (~0.3 s), sent as a base64 WAV. `chunk_index` counts the pieces inside the segment:

```json
{
  "segment_id": 0,
  "chunk_index": 3,
  "sample_rate": 48000,
  "audio_samples": 15360,
  "audio_duration": 0.32,
  "audio_b64": "...",
  "voice_id": "Binh",
  "synth_method": "infer_stream",
  "worker_id": 0
}
```

With `RAG_TTS_STREAM_TTS=0` each segment is one chunk (`chunk_index` 0, `synth_method` `infer_segment`). The legacy `fast` engine outputs 24 kHz.

The UI schedules chunks progressively through Web Audio for live playback, and after `done` it merges decoded chunks into one replayable WAV blob for the `<audio>` control.

Streaming routes do not save final TTS audio to `outputs/` by default. They stream audio directly to the browser. Transcript files are written under:

```text
outputs/transcripts/
```

## Notes

- The custom route is the main route for demos.
- At ATIN, on the GPU engine, 2 workers were faster than 1, and 3+ were slower because of GPU/runtime contention. This has not been measured again on the CPU setup.
- Keep model weights out of Git. The `.gitignore` excludes `rag_tts_app/resources/weights/`.
