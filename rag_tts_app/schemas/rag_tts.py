from __future__ import annotations

from pydantic import BaseModel, Field


class AsrTranscribeResponse(BaseModel):
    transcript: str
    transcript_path: str
    timings: dict[str, float]


class RagAskRequest(BaseModel):
    question: str = Field(..., description="Question for RAG")
    workspace_id: str | None = None
    document_ids: list[str] | None = None
    system_prompt_id: str | None = None
    history: list[list[str]] | None = None
    timeout: int = 120


class RagAskResponse(BaseModel):
    answer: str
    timings: dict[str, float]
    source_documents: list[str] = Field(default_factory=list)
    workspace_id: str | None = None


class SynthesizeRequest(BaseModel):
    question: str | None = Field(default=None, description="Question for RAG")
    answer: str | None = Field(default=None, description="Precomputed answer text")
    workspace_id: str | None = None
    document_ids: list[str] | None = None
    system_prompt_id: str | None = None
    history: list[list[str]] | None = None
    voice_id: str | None = None
    max_chars: int = 256
    temperature: float = 0.7
    max_answer_chars: int = 0
    timeout: int = 120


class SynthesizeResponse(BaseModel):
    output_path: str
    answer: str
    voice_id: str
    timings: dict[str, float]


class HealthResponse(BaseModel):
    ok: bool = True
    mode: str
    init_kwargs: dict[str, object]
    cached_voices: int


class SttRagTtsResponse(BaseModel):
    transcript: str
    output_path: str
    answer: str
    voice_id: str
    timings: dict[str, float]
