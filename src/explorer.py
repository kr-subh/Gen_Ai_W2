"""Public question-answering interface with source validation and fallback retry."""

from __future__ import annotations

import re
from typing import Protocol

from src.config import Settings, load_settings
from src.generator import GenerationResult, LLMGenerator
from src.retriever import ChromaRetriever, RetrievedChunk

CHUNK_ID_RE = re.compile(r"\b(page_[\d-]+_chunk_\d+)\b")


class RetrieverProtocol(Protocol):
    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]: ...


class GeneratorProtocol(Protocol):
    def generate(self, question: str, chunks: list[RetrievedChunk]) -> GenerationResult: ...


def _validate_and_format(
    result: GenerationResult, retrieved_chunks: list[RetrievedChunk]
) -> dict | None:
    """Validate that cited sources exist in retrieved_chunks and support is complete."""
    if not result.supported or result.missing_info:
        return None
    if not result.answer or result.answer.strip().lower() == "[not found]":
        return None

    retrieved_ids = {c.chunk_id for c in retrieved_chunks}
    valid_sources: list[str] = []
    for src in result.cited_sources:
        candidate = src
        if candidate not in retrieved_ids:
            match = CHUNK_ID_RE.search(src)
            if match:
                candidate = match.group(1)
        if candidate in retrieved_ids and candidate not in valid_sources:
            valid_sources.append(candidate)

    if not valid_sources:
        return None

    return {"answer": result.answer.strip(), "sources": valid_sources}


def answer_with_components(
    question: str,
    retriever: RetrieverProtocol,
    generator: GeneratorProtocol,
    top_k: int = 5,
    expanded_top_k: int = 12,
) -> dict:
    """Run retrieval, strict grounded generation, and expanded-context retry if needed."""
    cleaned_q = question.strip()
    if not cleaned_q:
        return {"answer": "[not found]", "sources": []}

    initial_chunks = retriever.retrieve(cleaned_q, top_k=top_k)
    if not initial_chunks:
        return {"answer": "[not found]", "sources": []}

    initial_result = generator.generate(cleaned_q, initial_chunks)
    validated = _validate_and_format(initial_result, initial_chunks)
    if validated is not None:
        return validated

    # Retry with expanded retrieval context when initial evidence is insufficient or partial
    if expanded_top_k > top_k:
        expanded_chunks = retriever.retrieve(cleaned_q, top_k=expanded_top_k)
        if len(expanded_chunks) > len(initial_chunks):
            expanded_result = generator.generate(cleaned_q, expanded_chunks)
            validated_expanded = _validate_and_format(expanded_result, expanded_chunks)
            if validated_expanded is not None:
                return validated_expanded

    return {"answer": "[not found]", "sources": []}


def answer(question: str, settings: Settings | None = None) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    cfg = settings or load_settings()
    retriever = ChromaRetriever(cfg)
    generator = LLMGenerator(cfg)
    return answer_with_components(
        question=question,
        retriever=retriever,
        generator=generator,
        top_k=cfg.retrieval_top_k,
        expanded_top_k=cfg.retrieval_expanded_top_k,
    )
