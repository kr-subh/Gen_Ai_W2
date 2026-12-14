"""Configuration management and operational error definitions."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv


class OperationalError(Exception):
    """Raised when an operational failure occurs (distinct from [not found])."""


class ConfigurationError(OperationalError):
    """Raised when required configuration or API credentials are missing/invalid."""


class IndexNotReadyError(OperationalError):
    """Raised when the persistent ChromaDB index is missing or unreadable."""


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    pdf_path: str
    chroma_persist_dir: Path
    chroma_collection_name: str
    embedding_model: str
    chunk_target_words: int
    chunk_max_words: int
    chunk_overlap_words: int
    retrieval_top_k: int
    retrieval_expanded_top_k: int
    llm_provider: str
    llm_model: str
    llm_temperature: float
    ollama_base_url: str
    openai_api_key: str
    openai_base_url: str
    gemini_api_key: str


def load_settings(env_file: str | Path | None = None) -> Settings:
    """Load settings from .env (if present) and environment variables."""
    if env_file is not None:
        load_dotenv(dotenv_path=env_file, override=False)
    else:
        load_dotenv(override=False)

    return Settings(
        pdf_path=os.getenv("PDF_PATH", "").strip(),
        chroma_persist_dir=Path(os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")).resolve(),
        chroma_collection_name=os.getenv(
            "CHROMA_COLLECTION_NAME", "classical_statecraft_explorer"
        ).strip(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip(),
        chunk_target_words=int(os.getenv("CHUNK_TARGET_WORDS", "240")),
        chunk_max_words=int(os.getenv("CHUNK_MAX_WORDS", "300")),
        chunk_overlap_words=int(os.getenv("CHUNK_OVERLAP_WORDS", "40")),
        retrieval_top_k=int(os.getenv("RETRIEVAL_TOP_K", "5")),
        retrieval_expanded_top_k=int(os.getenv("RETRIEVAL_EXPANDED_TOP_K", "12")),
        llm_provider=os.getenv("LLM_PROVIDER", "ollama").strip().lower(),
        llm_model=os.getenv("LLM_MODEL", "qwen2.5:3b").strip(),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
    )
