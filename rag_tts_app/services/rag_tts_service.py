from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import json
import os
import sys
import time
from threading import Lock
from typing import Any

import requests

from rag_tts_app.core.settings import Settings
from rag_tts_app.schemas.rag_tts import SttRagTtsResponse, SynthesizeRequest, SynthesizeResponse
from rag_tts_app.services.asr_zipformer_service import ZipformerAsrService
from rag_tts_app.services.speech_text import Lexicon, load_lexicon, to_speech_text


def _vieneu_src_candidates() -> list[Path]:
    package_root = Path(__file__).resolve().parents[1]
    repo_root = package_root.parent
    parent_dir = repo_root.parent

    candidates: list[Path] = []
    for env_name in ("VIENEU_SRC", "RAG_TTS_VIENEU_SRC"):
        env_value = (os.getenv(env_name) or "").strip()
        if env_value:
            candidates.append(Path(env_value).expanduser())

    candidates.extend(
        [
            repo_root / "VieNeu-TTS" / "src",
            parent_dir / "VieNeu-TTS" / "src",
            parent_dir / "chunking" / "VieNeu-TTS" / "src",
        ]
    )

    seen: set[Path] = set()
    unique: list[Path] = []
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(resolved)
    return unique


def _load_vieneu_class() -> Any:
    try:
        from vieneu import Vieneu  # type: ignore

        return Vieneu
    except ImportError:
        for candidate in _vieneu_src_candidates():
            if candidate.exists():
                sys.path.insert(0, str(candidate))
                from vieneu import Vieneu  # type: ignore

                return Vieneu

        searched = ", ".join(str(path) for path in _vieneu_src_candidates())
        raise ImportError(
            "VieNeu-TTS is not installed. Install `vieneu` or clone VieNeu-TTS and set "
            f"VIENEU_SRC. Searched: {searched}"
        )


def _has_cuda() -> bool:
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False


# The engine deployed at ATIN: VieNeu-TTS v1 backbone served by LMDeploy + NeuCodec
# on GPU. Newer `vieneu` releases call this a legacy mode; it needs
# `pip install lmdeploy "vieneu[legacy]"` and works best on Linux (Triton codec).
_LEGACY_FAST_KWARGS: dict[str, Any] = {
    "backbone_repo": "pnnbao-ump/VieNeu-TTS",
    "backbone_device": "cuda",
    "codec_repo": "neuphonic/distill-neucodec",
    "codec_device": "cuda",
    "memory_util": 0.3,
    "tp": 1,
    "enable_prefix_caching": False,
    "enable_triton": True,
    "max_batch_size": 4,
}

# CPU fallback that needs only the minimal `vieneu` install (ONNX Runtime).
_V3TURBO_CPU: tuple[str, dict[str, Any]] = ("v3turbo", {"device": "cpu"})


def _resolve_profile(tts_mode: str, tts_device: str) -> tuple[str, dict[str, Any]]:
    """Map RAG_TTS_MODE / RAG_TTS_DEVICE to a `Vieneu(mode=..., **kwargs)` call.

    auto (default) -> v3turbo: GPU (PyTorch) if CUDA is available, else CPU (ONNX).
    v3turbo        -> v3turbo on the requested device.
    fast | legacy  -> the ATIN engine (LMDeploy backbone + NeuCodec on GPU).
    turbo          -> legacy v2 turbo (needs llama-cpp-python on CPU).
    """
    mode = (tts_mode or "auto").strip().lower()
    device = (tts_device or "auto").strip().lower()

    if mode in {"auto", "v3turbo"}:
        if device == "cpu":
            return _V3TURBO_CPU
        if device in {"gpu", "cuda"} or _has_cuda():
            return "v3turbo", {"device": "cuda"}
        return _V3TURBO_CPU

    if mode in {"fast", "legacy"} or (mode == "standard" and device in {"gpu", "cuda"}):
        return "fast", dict(_LEGACY_FAST_KWARGS)

    if mode == "turbo":
        if device in {"gpu", "cuda"}:
            return "turbo", {"device": "gpu"}
        if device == "cpu":
            return "turbo", {"device": "cpu"}

    return mode, {}


def _is_cuda_startup_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "cuda out of memory" in msg
        or "cublas_status_alloc_failed" in msg
        or "onnxruntimeerror" in msg and "cuda" in msg
    )


def _match_preset_voice(voices: list[tuple[str, str]], requested: str) -> str | None:
    target = (requested or "").strip().lower()
    if not target:
        return None

    for label, voice_id in voices:
        label_l = str(label).strip().lower()
        voice_id_l = str(voice_id).strip().lower()
        if target == voice_id_l or target == label_l:
            return voice_id
        if target in label_l or target in voice_id_l or label_l in target:
            return voice_id
    return None


@dataclass
class RuntimeState:
    tts: Any
    selected_mode: str
    selected_kwargs: dict[str, Any]
    init_elapsed: float
    voice_cache: dict[str, Any]


@dataclass
class RagAnswerResult:
    answer: str
    elapsed: float
    source_documents: list[str]
    workspace_id: str | None
    raw: dict[str, Any]


class RagTtsService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = Lock()
        self._runtime: RuntimeState | None = None
        self._asr: ZipformerAsrService | None = None
        self.tts_lexicon: Lexicon = (
            load_lexicon(settings.tts_pronunciation_file) if settings.tts_pronunciation_file else []
        )

    def speech_text(self, raw_text: str) -> str:
        """Text actually sent to TTS: Markdown removed, domain words respelled."""
        return to_speech_text(raw_text, self.tts_lexicon)

    def initialize(self) -> RuntimeState:
        with self._lock:
            if self._runtime is not None:
                return self._runtime

            Vieneu = _load_vieneu_class()
            selected_mode, init_kwargs = _resolve_profile(self.settings.tts_mode, self.settings.tts_device)
            selected_mode_requested = selected_mode

            init_t0 = time.perf_counter()
            try:
                tts = Vieneu(mode=selected_mode, **init_kwargs)
                init_elapsed = time.perf_counter() - init_t0
            except Exception as exc:
                if not _is_cuda_startup_error(exc):
                    raise
                fallback_mode, fallback_kwargs = _V3TURBO_CPU
                tts = Vieneu(mode=fallback_mode, **fallback_kwargs)
                init_elapsed = time.perf_counter() - init_t0
                selected_mode = fallback_mode
                init_kwargs = {**fallback_kwargs, "fallback_from": f"{selected_mode_requested}:cuda_error"}

            runtime = RuntimeState(
                tts=tts,
                selected_mode=selected_mode,
                selected_kwargs=init_kwargs,
                init_elapsed=init_elapsed,
                voice_cache={},
            )

            if self.settings.default_voice_id.strip():
                self._choose_voice(runtime, self.settings.default_voice_id.strip())

            self._runtime = runtime
            return runtime

    def health(self) -> dict[str, Any]:
        runtime = self.initialize()
        return {
            "ok": True,
            "mode": runtime.selected_mode,
            "init_kwargs": runtime.selected_kwargs,
            "cached_voices": len(runtime.voice_cache),
        }

    def initialize_asr(self) -> None:
        if self.settings.asr_model != "zipformer":
            raise ValueError(f"Unsupported ASR model: {self.settings.asr_model}")

        self.get_asr().initialize()

    def get_asr(self) -> ZipformerAsrService:
        """The shared offline Zipformer service (also used by streaming ASR)."""
        if self._asr is None:
            s = self.settings
            self._asr = ZipformerAsrService(
                repo_id=s.asr_repo_id,
                local_dir=s.asr_weights_dir,
                num_threads=s.asr_num_threads,
                hotwords_file=s.asr_hotwords_file,
                hotwords_score=s.asr_hotwords_score,
                max_active_paths=s.asr_max_active_paths,
            )
        return self._asr

    def transcribe_audio(self, audio_bytes: bytes, *, suffix: str) -> str:
        text, _ = self.transcribe_audio_with_stats(audio_bytes, suffix=suffix)
        return text

    def transcribe_audio_with_stats(self, audio_bytes: bytes, *, suffix: str) -> tuple[str, dict[str, float]]:
        return self.get_asr().transcribe_audio_bytes_with_stats(audio_bytes, suffix=suffix)

    def ask_rag(
        self,
        *,
        question: str,
        workspace_id: str | None,
        document_ids: list[str] | None = None,
        system_prompt_id: str | None = None,
        history: list[list[str]] | None = None,
        timeout: int = 120,
    ) -> tuple[str, float]:
        result = self.ask_rag_with_metadata(
            question=question,
            workspace_id=workspace_id,
            document_ids=document_ids,
            system_prompt_id=system_prompt_id,
            history=history,
            timeout=timeout,
        )
        return result.answer, result.elapsed

    def ask_rag_with_metadata(
        self,
        *,
        question: str,
        workspace_id: str | None,
        document_ids: list[str] | None = None,
        system_prompt_id: str | None = None,
        history: list[list[str]] | None = None,
        timeout: int = 120,
    ) -> RagAnswerResult:
        q = (question or "").strip()
        if not q:
            raise ValueError("Question is required")

        payload = _build_rag_payload(
            question=q,
            workspace_id=workspace_id or self.settings.workspace_id,
            document_ids=document_ids,
            system_prompt_id=system_prompt_id or self.settings.system_prompt_id,
            history=history,
        )

        rag_t0 = time.perf_counter()
        resp = requests.post(self.settings.rag_url, json=payload, timeout=timeout)
        try:
            resp.raise_for_status()
        except requests.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else None
            if status_code is not None and 400 <= status_code < 500:
                detail = _extract_http_error_detail(exc.response)
                raise ValueError(f"RAG rejected request ({status_code}): {detail}") from exc
            raise
        chat_json = resp.json()
        rag_elapsed = time.perf_counter() - rag_t0
        answer = str(chat_json.get("answer", "")).strip()
        source_documents = _string_list(chat_json.get("source_documents"))
        response_workspace_id = chat_json.get("workspace_id") or payload.get("workspace_id")
        return RagAnswerResult(
            answer=answer,
            elapsed=rag_elapsed,
            source_documents=source_documents,
            workspace_id=str(response_workspace_id) if response_workspace_id else None,
            raw=chat_json,
        )

    def synthesize(self, req: SynthesizeRequest) -> SynthesizeResponse:
        runtime = self.initialize()

        total_t0 = time.perf_counter()
        timings = {
            "rag": 0.0,
            "infer": 0.0,
            "save": 0.0,
            "total": 0.0,
        }

        text = (req.answer or "").strip()
        if not text:
            question = (req.question or "").strip()
            if not question:
                raise ValueError("Provide either question or answer")

            text, rag_elapsed = self.ask_rag(
                question=question,
                workspace_id=req.workspace_id,
                document_ids=req.document_ids,
                system_prompt_id=req.system_prompt_id,
                history=req.history,
                timeout=req.timeout,
            )
            timings["rag"] = rag_elapsed

        if not text:
            raise ValueError("Empty answer from RAG")

        if req.max_answer_chars > 0 and len(text) > req.max_answer_chars:
            cut = text[: req.max_answer_chars]
            # end on a word boundary, not mid-word
            text = (cut.rsplit(None, 1)[0] if " " in cut.strip() else cut).rstrip()

        # The response keeps the raw answer (for display); TTS reads the cleaned text,
        # as the streaming pipelines do. Raw Markdown made VieNeu read "**" and "|".
        spoken = self.speech_text(text)
        if not spoken:
            raise ValueError("Answer has no speakable text")

        selected_voice_id, voice_data = self._choose_voice(runtime, req.voice_id)

        infer_t0 = time.perf_counter()
        audio = runtime.tts.infer(
            text=spoken,
            voice=voice_data,
            max_chars=req.max_chars,
            temperature=req.temperature,
        )
        timings["infer"] = time.perf_counter() - infer_t0

        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_path = self.settings.output_dir / f"rag_tts_{ts}.wav"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        save_t0 = time.perf_counter()
        runtime.tts.save(audio, str(out_path))
        timings["save"] = time.perf_counter() - save_t0
        timings["total"] = time.perf_counter() - total_t0

        return SynthesizeResponse(
            output_path=str(out_path),
            answer=text,
            voice_id=selected_voice_id,
            timings=timings,
        )

    def stt_rag_tts(
        self,
        *,
        audio_bytes: bytes,
        audio_suffix: str,
        workspace_id: str | None,
        system_prompt_id: str | None,
        voice_id: str | None,
        max_chars: int,
        temperature: float,
        max_answer_chars: int,
        timeout: int,
    ) -> SttRagTtsResponse:
        total_t0 = time.perf_counter()
        timings = {
            "asr": 0.0,
            "rag": 0.0,
            "infer": 0.0,
            "save": 0.0,
            "total": 0.0,
        }

        asr_t0 = time.perf_counter()
        transcript = self.transcribe_audio(audio_bytes, suffix=audio_suffix)
        timings["asr"] = time.perf_counter() - asr_t0

        synth = self.synthesize(
            SynthesizeRequest(
                question=transcript,
                workspace_id=workspace_id,
                system_prompt_id=system_prompt_id,
                voice_id=voice_id,
                max_chars=max_chars,
                temperature=temperature,
                max_answer_chars=max_answer_chars,
                timeout=timeout,
            )
        )

        synth_timings = synth.timings or {}
        timings["rag"] = float(synth_timings.get("rag", 0.0))
        timings["infer"] = float(synth_timings.get("infer", 0.0))
        timings["save"] = float(synth_timings.get("save", 0.0))
        timings["total"] = time.perf_counter() - total_t0

        return SttRagTtsResponse(
            transcript=transcript,
            output_path=synth.output_path,
            answer=synth.answer,
            voice_id=synth.voice_id,
            timings=timings,
        )

    def list_voices(self) -> dict[str, Any]:
        """Preset voices of the loaded TTS model, and the one a request without voice_id gets."""
        runtime = self.initialize()
        voices = runtime.tts.list_preset_voices()
        default_id, _ = self._choose_voice(runtime, self.settings.default_voice_id.strip() or None)
        return {"default": default_id, "voices": [{"id": vid, "label": label} for label, vid in voices]}

    def _choose_voice(self, runtime: RuntimeState, voice_id: str | None) -> tuple[str, Any]:
        if voice_id and voice_id in runtime.voice_cache:
            return voice_id, runtime.voice_cache[voice_id]

        voices = runtime.tts.list_preset_voices()
        if not voices:
            raise RuntimeError("No preset voices available in model.")

        if voice_id:
            chosen_id = _match_preset_voice(voices, voice_id) or voice_id
        else:
            chosen_id = voices[1][1] if len(voices) > 1 else voices[0][1]

        if chosen_id not in {vid for _, vid in voices}:
            fallback = _match_preset_voice(voices, "Tuyen") or voices[0][1]
            chosen_id = fallback

        voice = runtime.tts.get_preset_voice(chosen_id)
        runtime.voice_cache[chosen_id] = voice
        return chosen_id, voice


def _build_rag_payload(
    *,
    question: str,
    workspace_id: str | None,
    document_ids: list[str] | None,
    system_prompt_id: str | None,
    history: list[list[str]] | None,
) -> dict[str, Any]:
    cleaned_document_ids = _string_list(document_ids)
    resolved_workspace_id = (workspace_id or "").strip()
    if not resolved_workspace_id and not cleaned_document_ids:
        raise ValueError("workspace_id or document_ids is required")

    payload: dict[str, Any] = {
        "question": question,
        "history": _normalize_history(history),
    }
    if resolved_workspace_id:
        payload["workspace_id"] = resolved_workspace_id
    if cleaned_document_ids:
        payload["document_ids"] = cleaned_document_ids

    resolved_system_prompt_id = (system_prompt_id or "").strip()
    if resolved_system_prompt_id:
        payload["system_prompt_id"] = resolved_system_prompt_id
    return payload


def _normalize_history(history: list[list[str]] | None) -> list[list[str]]:
    normalized: list[list[str]] = []
    for item in history or []:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        user_text = str(item[0] or "").strip()
        assistant_text = str(item[1] or "").strip()
        if user_text or assistant_text:
            normalized.append([user_text, assistant_text])
    return normalized


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = str(item or "").strip()
        if text and text not in seen:
            out.append(text)
            seen.add(text)
    return out


def _extract_http_error_detail(response: requests.Response) -> str:
    body = (response.text or "").strip()
    if not body:
        return "No detail"
    try:
        payload = json.loads(body)
        detail = payload.get("detail")
        if isinstance(detail, str) and detail.strip():
            return detail.strip()
    except Exception:
        pass
    return body[:400]
