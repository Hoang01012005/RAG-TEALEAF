"""Gói xử lý dữ liệu, Embedding, Indexing, Hybrid Retrieval và Generation cho hệ thống RAG chè xanh."""

from __future__ import annotations

from typing import Any

__all__ = [
    "EmbeddingService",
    "get_embedding_service",
    "build_index",
    "TeaLeafRetriever",
    "RetrievedChunk",
    "TeaLeafRagService",
    "rag_service",
    "GeminiNotConfiguredError",
    "LLMGenerationError",
    "GeminiGenerationError",
]


def __getattr__(name: str) -> Any:
    if name in ("EmbeddingService", "get_embedding_service"):
        from rag.embeddings import EmbeddingService, get_embedding_service

        return EmbeddingService if name == "EmbeddingService" else get_embedding_service
    if name == "build_index":
        from rag.indexer import build_index

        return build_index
    if name in ("TeaLeafRetriever", "RetrievedChunk"):
        from rag.retriever import RetrievedChunk, TeaLeafRetriever

        return TeaLeafRetriever if name == "TeaLeafRetriever" else RetrievedChunk
    if name in (
        "TeaLeafRagService",
        "rag_service",
        "GeminiNotConfiguredError",
        "LLMGenerationError",
        "GeminiGenerationError",
    ):
        from rag.generator import (
            GeminiGenerationError,
            GeminiNotConfiguredError,
            LLMGenerationError,
            TeaLeafRagService,
            rag_service,
        )

        mapping = {
            "TeaLeafRagService": TeaLeafRagService,
            "rag_service": rag_service,
            "GeminiNotConfiguredError": GeminiNotConfiguredError,
            "LLMGenerationError": LLMGenerationError,
            "GeminiGenerationError": GeminiGenerationError,
        }
        return mapping[name]
    raise AttributeError(f"module 'rag' has no attribute {name!r}")
