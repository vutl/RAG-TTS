# RAG-TTS

FastAPI application for testing an end-to-end Vietnamese voice pipeline:

```text
Audio input -> ASR -> streaming RAG -> segmented TTS -> streamed audio playback
```

The app is designed as a thin integration layer around:

- a RAG chat API that supports SSE-style streaming,
- Zipformer ASR through `sherpa-onnx`,
- VieNeu-TTS for Vietnamese speech synthesis,
- a browser UI for recording, upload, live transcript, RAG answer, and streamed TTS playback.

Model weights, generated outputs, logs, and Python caches are intentionally ignored by Git.

## What This App Does

- Accepts microphone recordings or uploaded audio from the UI.
- Runs local ASR and emits `asr_done` as soon as transcription finishes.
- Sends the transcript or typed question to the RAG API with `stream=true`.
- Aggregates RAG deltas into readable text segments.
- Synthesizes each segment with VieNeu-TTS.
- Streams each audio segment back to the browser through Server-Sent Events.
- Supports a custom TTS worker pool for parallel segment synthesis while preserving audio order.

## Repository Layout

```text
rag_tts_app/
  api/
    app.py                         FastAPI app and UI mount
    routers/
      pipeline_stream.py           ASR->RAG->TTS and RAG->TTS streaming endpoints
      rag.py                       RAG helper endpoints
      rag_tts.py                   non-stream RAG/TTS endpoints
      tts.py                       TTS endpoints
      asr.py                       ASR endpoints
  core/
    settings.py                    environment-driven app settings
  services/
    asr_zipformer_service.py       Zipformer ASR wrapper
    rag_stream_client.py           RAG SSE delta client
    rag_tts_service.py             VieNeu runtime and non-stream helpers
    streaming_pipeline_custom.py   main custom streaming pipeline
    streaming_pipeline_pipecat.py  experimental Pipecat-style pipeline
    streaming_text_aggregator.py   RAG delta -> TTS segment logic
  web/
    templates/index.html           browser UI
    static/app.js                  UI stream parser and audio playback
    static/styles.css              UI styles
```

## Requirements

This repo contains the application code only. It expects the runtime environment to already have the RAG API, VieNeu-TTS, ASR dependencies, and model weights available.

Typical runtime dependencies include:

- `fastapi`
- `uvicorn`
- `requests`
- `numpy`
- `soundfile`
- `torch`
- `torchaudio`
- `sherpa-onnx`
- `sentencepiece`
- VieNeu-TTS importable as `vieneu`, or available at `../VieNeu-TTS/src`

Weights are not tracked:

```text
resources/weights/
outputs/
```

## Configuration

Configuration is read from environment variables in `core/settings.py`.

Common variables:

```bash
RAG_CHAT_URL=http://192.168.1.198:1459/chat
RAG_WORKSPACE_ID=ws_779e3e04
RAG_SYSTEM_PROMPT_ID=t2s

RAG_TTS_OUTPUT_DIR=outputs
RAG_TTS_MODE=auto
RAG_TTS_DEVICE=auto
RAG_TTS_WORKERS=2

RAG_TTS_SEGMENT_MAX_CHARS=160
RAG_TTS_SEGMENT_MIN_CHARS=20
RAG_TTS_SEGMENT_IDLE_MS=700
RAG_TTS_RAG_READ_TIMEOUT=40

RAG_TTS_ASR_MODEL=zipformer
RAG_TTS_ASR_REPO_ID=hynt/Zipformer-30M-RNNT-6000h
RAG_TTS_ASR_WEIGHTS_DIR=rag_tts_app/resources/weights/zipformer
RAG_TTS_ASR_NUM_THREADS=4
RAG_TTS_PRELOAD_ASR=1
```

`RAG_TTS_WORKERS=2` is the recommended demo setting for the custom streaming route. It lets two TTS workers synthesize different RAG segments in parallel while an ordered emitter keeps playback in the correct segment order.

## Running Locally

From the parent project directory:

```bash
source /home/atin-tts/vutl/TTS/VieNeu-TTS/.venv/bin/activate
cd /home/atin-tts/vutl/TTS/chunking
RAG_TTS_WORKERS=2 python -m uvicorn rag_tts_app.api.app:app --host 127.0.0.1 --port 8050 --log-level info
```

Background run:

```bash
source /home/atin-tts/vutl/TTS/VieNeu-TTS/.venv/bin/activate
cd /home/atin-tts/vutl/TTS/chunking
RAG_TTS_WORKERS=2 nohup python -m uvicorn rag_tts_app.api.app:app --host 127.0.0.1 --port 8050 --log-level info > nohup_rag_tts.log 2>&1 &
```

Open the UI:

```text
http://127.0.0.1:8050/ui
```

## Browser Microphone Access

Browsers allow microphone access only on secure origins:

- `http://localhost`
- `http://127.0.0.1`
- HTTPS origins

For another machine to test the UI through this server, prefer one of these:

### SSH Local Port Forward

On the client machine:

```bash
ssh -L 8050:127.0.0.1:8050 <user>@192.168.1.198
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

- `audio`: uploaded audio file, supports `.wav`, `.flac`, `.mp3`, `.m4a`, `.ogg`, `.webm`, `.weba`, `.mp4`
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

The main pipeline is implemented in `services/streaming_pipeline_custom.py`.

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

Each `tts_chunk` is a WAV payload encoded as base64:

```json
{
  "segment_id": 0,
  "chunk_index": 0,
  "sample_rate": 24000,
  "audio_samples": 201120,
  "audio_duration": 8.38,
  "audio_b64": "...",
  "voice_id": "Binh",
  "synth_method": "infer_segment",
  "worker_id": 0
}
```

The UI schedules chunks progressively through Web Audio for live playback, and after `done` it merges decoded chunks into one replayable WAV blob for the `<audio>` control.

Streaming routes do not save final TTS audio to `outputs/` by default. They stream audio directly to the browser. Transcript files are written under:

```text
outputs/transcripts/
```

## Notes

- The custom route is the main route for demos.
- `RAG_TTS_WORKERS=2` has shown better TTS latency than `1` worker in local tests.
- `3+` workers may be slower due to GPU/runtime contention.
- Keep model weights out of Git. The `.gitignore` excludes `resources/weights/`.
