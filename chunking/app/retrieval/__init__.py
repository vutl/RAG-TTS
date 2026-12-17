"""Retrieval package scaffold and shared result types."""

from app.retrieval.context_builder import ContextBuildResult, ContextBuilder
from app.domain.types import Citation, RetrievedChunk, RetrievedImage, RetrievalResult

__all__ = [
    "Citation",
    "ContextBuildResult",
    "ContextBuilder",
    "RetrievedChunk",
    "RetrievedImage",
    "RetrievalResult",
]
