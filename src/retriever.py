"""Persistent ChromaDB retrieval without re-embedding the source PDF."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import IndexNotReadyError, Settings
from src.ingest import manifest_path_for

_MODEL_CACHE: dict[str, SentenceTransformer] = {}


@dataclass(frozen=True)
class RetrievedChunk:
    """A single chunk returned from ChromaDB similarity search."""

    chunk_id: str
    text: str
    pages: str
    page_start: int
    page_end: int
    distance: float


def _get_embedding_model(model_name: str) -> SentenceTransformer:
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]


class ChromaRetriever:
    """Reopens an existing persistent ChromaDB collection and performs semantic search."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        m_path = manifest_path_for(settings)
        if not settings.chroma_persist_dir.exists() or not m_path.exists():
            raise IndexNotReadyError(
                f"ChromaDB index not found at {settings.chroma_persist_dir}. "
                "Run indexing first (e.g., `python cli.py index`)."
            )

        try:
            self.manifest: dict[str, Any] = json.loads(m_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise IndexNotReadyError(f"Unreadable index manifest at {m_path}: {exc}") from exc

        indexed_model = self.manifest.get("embedding_model")
        if indexed_model and indexed_model != settings.embedding_model:
            raise IndexNotReadyError(
                f"Configured embedding model '{settings.embedding_model}' does not match "
                f"indexed model '{indexed_model}'. Re-run indexing to update."
            )

        try:
            self.client = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))
            self.collection = self.client.get_collection(name=settings.chroma_collection_name)
            count = self.collection.count()
        except Exception as exc:
            raise IndexNotReadyError(
                f"Failed to open ChromaDB collection '{settings.chroma_collection_name}': {exc}"
            ) from exc

        if count == 0:
            raise IndexNotReadyError(
                f"ChromaDB collection '{settings.chroma_collection_name}' is empty."
            )

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Retrieve top_k relevant chunks for a query."""
        model = _get_embedding_model(self.settings.embedding_model)
        query_embedding = model.encode([query], show_progress_bar=False, normalize_embeddings=True).tolist()

        n_results = min(max(1, top_k), self.collection.count())
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        chunks: list[RetrievedChunk] = []
        for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
            meta = meta or {}
            chunks.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=doc,
                    pages=str(meta.get("pages", "")),
                    page_start=int(meta.get("page_start", 0)),
                    page_end=int(meta.get("page_end", 0)),
                    distance=float(dist),
                )
            )
        return chunks
