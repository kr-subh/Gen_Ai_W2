"""PDF ingestion, OCR readability checks, list-preserving chunking, and ChromaDB indexing."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import chromadb
import pymupdf
from sentence_transformers import SentenceTransformer

from src.config import ConfigurationError, Settings

LIST_ITEM_RE = re.compile(r"^\s*(?:\d+[.)]|[a-zA-Z][.)]|[-*•])\s+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class PageContent:
    """Extracted text and readability metadata for a single PDF page."""

    page_number: int  # 1-based
    text: str
    char_count: int
    alnum_count: int
    image_count: int
    needs_ocr: bool


@dataclass(frozen=True)
class TextChunk:
    """A stable, page-attributed text chunk ready for embedding."""

    chunk_id: str
    text: str
    page_start: int
    page_end: int
    pages: str
    word_count: int


@dataclass(frozen=True)
class _Block:
    page_number: int
    text: str
    word_count: int


@dataclass(frozen=True)
class IndexResult:
    """Summary returned by index_pdf()."""

    reused: bool
    pdf_sha256: str
    total_pages: int
    ocr_flagged_pages: list[int]
    chunk_count: int
    persist_dir: str
    collection_name: str
    embedding_model: str


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_pdf_pages(pdf_path: Path) -> tuple[list[PageContent], list[int]]:
    """Extract text page by page with 1-based page numbers and flag pages needing OCR."""
    if not pdf_path.exists() or not pdf_path.is_file():
        raise ConfigurationError(f"PDF file not found or inaccessible: {pdf_path}")

    pages: list[PageContent] = []
    ocr_flagged_pages: list[int] = []

    with pymupdf.open(pdf_path) as doc:
        for idx, page in enumerate(doc):
            page_number = idx + 1  # Preserve 1-based PDF page numbers
            raw_text = page.get_text("text") or ""
            cleaned = "\n".join(line.rstrip() for line in raw_text.splitlines()).strip()
            char_count = len(cleaned)
            alnum_count = sum(1 for ch in cleaned if ch.isalnum())
            image_count = len(page.get_images())
            needs_ocr = char_count < 40 or alnum_count < 20
            if needs_ocr:
                ocr_flagged_pages.append(page_number)

            pages.append(
                PageContent(
                    page_number=page_number,
                    text=cleaned,
                    char_count=char_count,
                    alnum_count=alnum_count,
                    image_count=image_count,
                    needs_ocr=needs_ocr,
                )
            )

    return pages, ocr_flagged_pages


def _word_count(text: str) -> int:
    return len(text.split())


def _split_page_into_blocks(page: PageContent, max_words: int) -> list[_Block]:
    """Group list items with their immediately preceding intro/explanation where possible."""
    if not page.text:
        return []

    lines = [line.strip() for line in page.text.splitlines()]
    raw_blocks: list[str] = []
    current_lines: list[str] = []
    in_list = False

    for line in lines:
        if not line:
            if current_lines:
                raw_blocks.append("\n".join(current_lines))
                current_lines = []
            in_list = False
            continue

        is_list_item = bool(LIST_ITEM_RE.match(line))
        if is_list_item:
            # Keep list items attached to the preceding intro line(s) if they exist
            current_lines.append(line)
            in_list = True
        else:
            if in_list:
                # Continuation line of a list item vs new paragraph:
                # If previous line ended with sentence punctuation and this looks like a new heading/section,
                # start a new block; otherwise attach to current list item.
                prev = current_lines[-1] if current_lines else ""
                if prev.endswith((".", ":", ";")) and (
                    line.isupper() or line.startswith(("Operational ", "Page ", "CHAPTER ", "BOOK ", "PART "))
                ):
                    raw_blocks.append("\n".join(current_lines))
                    current_lines = [line]
                    in_list = False
                else:
                    current_lines.append(line)
            else:
                current_lines.append(line)

    if current_lines:
        raw_blocks.append("\n".join(current_lines))

    # Split any oversized block at sentence boundaries
    blocks: list[_Block] = []
    for text in raw_blocks:
        wc = _word_count(text)
        if wc <= max_words:
            blocks.append(_Block(page_number=page.page_number, text=text, word_count=wc))
            continue

        sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
        buf: list[str] = []
        buf_words = 0
        for sent in sentences:
            swc = _word_count(sent)
            if buf and buf_words + swc > max_words:
                joined = " ".join(buf)
                blocks.append(_Block(page_number=page.page_number, text=joined, word_count=_word_count(joined)))
                buf = [sent]
                buf_words = swc
            else:
                buf.append(sent)
                buf_words += swc
        if buf:
            joined = " ".join(buf)
            blocks.append(_Block(page_number=page.page_number, text=joined, word_count=_word_count(joined)))

    return blocks


def _tail_overlap_blocks(blocks: list[_Block], overlap_words: int) -> list[_Block]:
    """Select trailing blocks totaling up to ~overlap_words, guaranteeing forward progress."""
    if overlap_words <= 0 or len(blocks) <= 1:
        return []

    selected: list[_Block] = []
    total = 0
    # Never keep all blocks (leave at least the first block out to guarantee progress)
    for blk in reversed(blocks[1:]):
        if selected and total + blk.word_count > overlap_words * 1.5:
            break
        selected.append(blk)
        total += blk.word_count
        if total >= overlap_words:
            break
    selected.reverse()
    return selected


def chunk_pages(
    pages: list[PageContent],
    target_words: int = 240,
    max_words: int = 300,
    overlap_words: int = 40,
) -> list[TextChunk]:
    """Split extracted pages into overlapping chunks with stable IDs and page ranges."""
    all_blocks: list[_Block] = []
    for page in pages:
        all_blocks.extend(_split_page_into_blocks(page, max_words=max_words))

    if not all_blocks:
        return []

    chunks: list[TextChunk] = []
    idx = 0
    chunk_num = 1
    current: list[_Block] = []
    current_words = 0

    while idx < len(all_blocks):
        blk = all_blocks[idx]
        if current and current_words + blk.word_count > max_words:
            chunks.append(_build_chunk(chunk_num, current))
            chunk_num += 1
            overlap = _tail_overlap_blocks(current, overlap_words)
            current = overlap
            current_words = sum(b.word_count for b in current)
            # If even after overlap adding blk exceeds max_words, drop overlap so we don't stall
            if current and current_words + blk.word_count > max_words:
                current = []
                current_words = 0
            continue

        current.append(blk)
        current_words += blk.word_count
        idx += 1

        if current_words >= target_words and idx < len(all_blocks):
            chunks.append(_build_chunk(chunk_num, current))
            chunk_num += 1
            overlap = _tail_overlap_blocks(current, overlap_words)
            current = overlap
            current_words = sum(b.word_count for b in current)

    if current:
        # Avoid emitting a tiny trailing chunk that is identical to the previous overlap
        if not chunks or _word_count("\n\n".join(b.text for b in current)) > overlap_words:
            chunks.append(_build_chunk(chunk_num, current))

    return chunks


def _build_chunk(chunk_num: int, blocks: list[_Block]) -> TextChunk:
    page_start = min(b.page_number for b in blocks)
    page_end = max(b.page_number for b in blocks)
    pages_label = str(page_start) if page_start == page_end else f"{page_start}-{page_end}"
    chunk_id = f"page_{pages_label}_chunk_{chunk_num:04d}"
    text = "\n\n".join(b.text for b in blocks)
    return TextChunk(
        chunk_id=chunk_id,
        text=text,
        page_start=page_start,
        page_end=page_end,
        pages=pages_label,
        word_count=_word_count(text),
    )


def manifest_path_for(settings: Settings) -> Path:
    """Return path to the index manifest file inside the Chroma persist directory."""
    return settings.chroma_persist_dir / "index_manifest.json"


def _expected_manifest_config(settings: Settings, pdf_sha256: str) -> dict[str, Any]:
    return {
        "pdf_sha256": pdf_sha256,
        "embedding_model": settings.embedding_model,
        "collection_name": settings.chroma_collection_name,
        "chunk_target_words": settings.chunk_target_words,
        "chunk_max_words": settings.chunk_max_words,
        "chunk_overlap_words": settings.chunk_overlap_words,
    }


def index_pdf(settings: Settings, force: bool = False) -> IndexResult:
    """Extract, chunk, embed, and persist the PDF into ChromaDB unless an unchanged index exists."""
    if not settings.pdf_path:
        raise ConfigurationError("PDF_PATH is not configured.")
    pdf_path = Path(settings.pdf_path)
    if not pdf_path.exists():
        raise ConfigurationError(f"PDF file not found: {pdf_path}")

    pdf_sha256 = compute_file_sha256(pdf_path)
    settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
    m_path = manifest_path_for(settings)
    expected = _expected_manifest_config(settings, pdf_sha256)

    client = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))

    if not force and m_path.exists():
        try:
            existing_manifest = json.loads(m_path.read_text(encoding="utf-8"))
            matches = all(existing_manifest.get(k) == v for k, v in expected.items())
            if matches:
                collection = client.get_collection(name=settings.chroma_collection_name)
                if collection.count() == existing_manifest.get("chunk_count"):
                    return IndexResult(
                        reused=True,
                        pdf_sha256=pdf_sha256,
                        total_pages=existing_manifest["total_pages"],
                        ocr_flagged_pages=existing_manifest.get("ocr_flagged_pages", []),
                        chunk_count=existing_manifest["chunk_count"],
                        persist_dir=str(settings.chroma_persist_dir),
                        collection_name=settings.chroma_collection_name,
                        embedding_model=settings.embedding_model,
                    )
        except Exception:
            # Fall through to rebuild if manifest or collection is incomplete/corrupt
            pass

    pages, ocr_flagged_pages = extract_pdf_pages(pdf_path)
    chunks = chunk_pages(
        pages,
        target_words=settings.chunk_target_words,
        max_words=settings.chunk_max_words,
        overlap_words=settings.chunk_overlap_words,
    )

    if not chunks:
        raise ConfigurationError("No readable text chunks were extracted from the PDF.")

    # Recreate collection cleanly
    try:
        client.delete_collection(name=settings.chroma_collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=settings.chroma_collection_name,
        metadata={
            "pdf_sha256": pdf_sha256,
            "embedding_model": settings.embedding_model,
            "chunk_target_words": settings.chunk_target_words,
            "chunk_max_words": settings.chunk_max_words,
            "chunk_overlap_words": settings.chunk_overlap_words,
        },
    )

    model = SentenceTransformer(settings.embedding_model)
    texts = [c.text for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True).tolist()

    collection.add(
        ids=[c.chunk_id for c in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {
                "page_start": c.page_start,
                "page_end": c.page_end,
                "pages": c.pages,
                "word_count": c.word_count,
            }
            for c in chunks
        ],
    )

    manifest_data = {
        **expected,
        "pdf_path": str(pdf_path),
        "total_pages": len(pages),
        "ocr_flagged_pages": ocr_flagged_pages,
        "chunk_count": len(chunks),
    }
    m_path.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")

    return IndexResult(
        reused=False,
        pdf_sha256=pdf_sha256,
        total_pages=len(pages),
        ocr_flagged_pages=ocr_flagged_pages,
        chunk_count=len(chunks),
        persist_dir=str(settings.chroma_persist_dir),
        collection_name=settings.chroma_collection_name,
        embedding_model=settings.embedding_model,
    )
