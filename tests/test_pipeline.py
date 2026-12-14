"""Automated unit tests for ingestion, chunking, retrieval validation, and error handling."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from src.config import ConfigurationError, IndexNotReadyError, Settings
from src.explorer import answer_with_components
from src.generator import GenerationResult, LLMGenerator
from src.ingest import PageContent, chunk_pages, extract_pdf_pages
from src.retriever import ChromaRetriever, RetrievedChunk


def test_chunk_pages_preserves_lists_and_page_ranges() -> None:
    intro_and_list = (
        "According to the Saptanga theory, a sovereign state has seven limbs:\n"
        "1. Swamin (The Sovereign Ruler)\n"
        "2. Amatya (The Council of Ministers)\n"
        "3. Janapada (The Territory and Population)\n"
        "4. Durga (The Fortified Capital)\n"
        "5. Kosha (The Royal Treasury)\n"
        "6. Danda (The Standing Army)\n"
        "7. Mitra (The Foreign Ally)\n"
    )
    filler = " ".join(["governance"] * 180)
    pages = [
        PageContent(page_number=8, text=intro_and_list + "\n\n" + filler, char_count=1200, alnum_count=1000, image_count=0, needs_ocr=False),
        PageContent(page_number=9, text=filler, char_count=1000, alnum_count=900, image_count=0, needs_ocr=False),
    ]
    chunks = chunk_pages(pages, target_words=220, max_words=300, overlap_words=40)
    assert len(chunks) >= 2
    assert chunks[0].chunk_id.startswith("page_8")
    assert "1. Swamin" in chunks[0].text
    assert "7. Mitra" in chunks[0].text
    assert all(c.word_count <= 300 for c in chunks)


def test_extract_pdf_pages_flags_ocr_on_blank_page(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "This is a readable page with sufficient text content for extraction.")
    doc.new_page()  # Blank page -> should be flagged for OCR
    doc.save(pdf_path)
    doc.close()

    pages, flagged = extract_pdf_pages(pdf_path)
    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert not pages[0].needs_ocr
    assert pages[1].page_number == 2
    assert pages[1].needs_ocr
    assert flagged == [2]


class _FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks
        self.calls: list[int] = []

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        self.calls.append(top_k)
        return self._chunks[:top_k]


class _FakeGenerator:
    def __init__(self, responses: list[GenerationResult]) -> None:
        self._responses = responses
        self.idx = 0

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        res = self._responses[self.idx]
        self.idx += 1
        return res


def test_answer_rejects_unretrieved_citation_and_falls_back() -> None:
    chunks = [
        RetrievedChunk("page_8_chunk_0001", "Some text", "8", 8, 8, 0.2),
        RetrievedChunk("page_9_chunk_0002", "More text", "9", 9, 9, 0.3),
    ]
    retriever = _FakeRetriever(chunks)
    generator = _FakeGenerator(
        [
            GenerationResult(supported=True, answer="Claim", cited_sources=["invented_id"], missing_info=False),
            GenerationResult(supported=True, answer="Claim", cited_sources=["invented_id"], missing_info=False),
        ]
    )
    res = answer_with_components("Test?", retriever, generator, top_k=1, expanded_top_k=2)
    assert res == {"answer": "[not found]", "sources": []}
    assert retriever.calls == [1, 2]


def test_answer_retries_with_expanded_context_and_succeeds() -> None:
    chunks = [
        RetrievedChunk("page_1_chunk_0001", "Topic mention only", "1", 1, 1, 0.4),
        RetrievedChunk("page_19_chunk_0005", "Three categories of Dutas...", "19", 19, 19, 0.2),
    ]
    retriever = _FakeRetriever(chunks)
    generator = _FakeGenerator(
        [
            GenerationResult(supported=False, answer="[not found]", cited_sources=[], missing_info=True),
            GenerationResult(
                supported=True,
                answer="Three categories: Nisrishtarthah, Parimitarthah, Shasanaharah.",
                cited_sources=["page_19_chunk_0005 | PDF Page(s): 19", "bogus_id"],
                missing_info=False,
            ),
        ]
    )
    res = answer_with_components("How many categories?", retriever, generator, top_k=1, expanded_top_k=2)
    assert res["answer"].startswith("Three categories")
    assert res["sources"] == ["page_19_chunk_0005"]


def test_operational_errors_are_distinct_from_not_found(tmp_path: Path) -> None:
    settings_missing_idx = Settings(
        pdf_path="",
        chroma_persist_dir=tmp_path / "missing_chroma",
        chroma_collection_name="test",
        embedding_model="all-MiniLM-L6-v2",
        chunk_target_words=240,
        chunk_max_words=300,
        chunk_overlap_words=40,
        retrieval_top_k=5,
        retrieval_expanded_top_k=12,
        llm_provider="ollama",
        llm_model="qwen2.5:3b",
        llm_temperature=0.0,
        ollama_base_url="http://localhost:11434",
        openai_api_key="",
        openai_base_url="https://api.openai.com/v1",
        gemini_api_key="",
    )
    with pytest.raises(IndexNotReadyError):
        ChromaRetriever(settings_missing_idx)

    settings_missing_key = Settings(
        **{**settings_missing_idx.__dict__, "llm_provider": "openai", "openai_api_key": ""}
    )
    with pytest.raises(ConfigurationError):
        LLMGenerator(settings_missing_key)
