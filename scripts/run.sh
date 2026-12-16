#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -f ".env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

export RAG_TTS_WORKERS="${RAG_TTS_WORKERS:-2}"
export RAG_TTS_PORT="${RAG_TTS_PORT:-8050}"
export RAG_TTS_HOST="${RAG_TTS_HOST:-127.0.0.1}"

exec python -m uvicorn rag_tts_app.api.app:app \
  --host "$RAG_TTS_HOST" \
  --port "$RAG_TTS_PORT" \
  --log-level info
