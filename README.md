# Project 5 — Classical Philosophy & Statecraft Text Explorer

A local, strictly evidence-grounded Retrieval-Augmented Generation (RAG) system built in Python using **PyMuPDF**, **Sentence-Transformers**, **ChromaDB**, and a configurable LLM generation backend.

It uses only the assigned source PDF (`arthashastra_and_gita_compendium_50p (1).pdf`, 50 pages) as its knowledge base, cites exact chunk/page sources for every supported claim, and returns `[not found]` when the document lacks direct evidence.

---

## 1. Setup Instructions

### Prerequisites
- Python 3.11+ (verified on Python 3.14.3)
- For local generation (default): [Ollama](https://ollama.com/) running locally with `qwen2.5:3b` (`ollama pull qwen2.5:3b`)
- Or an API key for an OpenAI-compatible or Google Gemini endpoint

### Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Configuration
Copy `.env.example` to `.env` and fill in your local settings (never commit `.env`):
```bash
cp .env.example .env
```

Key environment variables in `.env`:
- `PDF_PATH`: Path to the source PDF
- `CHROMA_PERSIST_DIR`: Local directory for ChromaDB persistence (default `./chroma_db`)
- `EMBEDDING_MODEL`: Local `sentence-transformers` model (default `all-MiniLM-L6-v2`)
- `LLM_PROVIDER`: `ollama` (default), `openai`, or `gemini`
- `LLM_MODEL`: Model name (default `qwen2.5:3b` for Ollama)
- `OPENAI_API_KEY` / `GEMINI_API_KEY`: Required only when using `openai` or `gemini`

---

## 2. Exact Commands

### Index the PDF (or reuse unchanged index)
```bash
.venv/bin/python cli.py index
```
To force a full rebuild:
```bash
.venv/bin/python cli.py index --force
```

### Reopen the persistent ChromaDB in a fresh process (without re-embedding)
```bash
.venv/bin/python cli.py verify-reopen
```

### Ask a custom question
```bash
.venv/bin/python cli.py ask "What are the seven constituent limbs of a sovereign state?"
```

### Run the five assessment questions
```bash
.venv/bin/python cli.py assess
```
This runs Q1–Q5 verbatim through `answer()`, writes `assessment_results.json`, and generates `portal_submission.txt`.

### Run automated unit tests
```bash
.venv/bin/python -m pytest -v
```

---

## 3. RAG Workflow & Architecture

1. **Page-by-Page Extraction & OCR Check (`src/ingest.py`)**:
   - Extracts text using `pymupdf` (`import pymupdf`) while preserving 1-based PDF page numbers.
   - Checks each page's character and alphanumeric counts (`char_count < 40` or `alnum_count < 20`) to flag pages that require OCR. All 50 pages of the assigned PDF extracted cleanly (`OCR Flagged: None`).
2. **List-Preserving Overlapping Chunking (`src/ingest.py`)**:
   - Groups numbered/bulleted lists with their immediately preceding introductory explanation so lists are not severed from context.
   - Builds chunks targeting **240 words** (max **300 words**) with **40 words** of trailing overlap.
   - Assigns each chunk a deterministic ID encoding its page or page range (e.g., `page_7-8_chunk_0008`) and stores `page_start`, `page_end`, `pages`, and `word_count` metadata. (Produces 51 chunks for the 50-page PDF.)
3. **Local Embeddings & ChromaDB Persistence (`src/ingest.py`, `src/retriever.py`)**:
   - Generates normalized embeddings locally using `sentence-transformers` (`all-MiniLM-L6-v2`).
   - Persists vectors, documents, and metadata in ChromaDB (`./chroma_db`), alongside `index_manifest.json` recording the PDF SHA-256 hash, embedding model, and chunking settings.
   - Subsequent runs of `cli.py index` verify the manifest and reuse the existing collection without re-embedding. `cli.py verify-reopen` and `answer()` reopen the persisted collection directly without touching the PDF.
4. **Strict Grounding, Citation Validation & Fallback (`src/generator.py`, `src/explorer.py`)**:
   - `answer(question: str) -> dict` retrieves `top_k=5` chunks and passes only the question and labeled passages to the generation model.
   - Embedded instructions or compliance notes inside the PDF are ignored as source text only.
   - The generator outputs structured JSON (`evidence_summary`, `supported`, `answer`, `cited_sources`, `missing_info`).
   - Cited sources are validated against the actual retrieved chunk IDs. If support is missing or partial, `answer()` retries with `expanded_top_k=12`. If still unsupported, it returns `{"answer": "[not found]", "sources": []}`.
   - Operational errors (`ConfigurationError`, `IndexNotReadyError`, `OperationalError`) raise distinct exceptions and exit non-zero, never masquerading as `[not found]`.

---

## 4. Assessment Results & PDF Verification

Expected answers were independently verified directly against the extracted PDF text (`evaluation/expected_answers.json`).

| ID | Question | PDF-Verified Expected Answer | Actual Generated Answer | Sources | Comparison |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Q1** | According to the Saptanga theory section of the provided text, what are the seven constituent limbs (Prakritis) of a sovereign state? | 7 limbs (Page 8): 1. Swamin, 2. Amatya, 3. Janapada, 4. Durga, 5. Kosha, 6. Danda or Bala, 7. Mitra | Lists all 7 limbs accurately: Swamin, Amatya, Janapada, Durga, Kosha, Danda or Bala, and Mitra with their descriptions. | `page_7-8_chunk_0008` (PDF Page 8) | **Match** (meaning + exact page verified) |
| **Q2** | In which year was the Battle of Plassey fought between the British East India Company and the Nawab of Bengal? | `[not found]` (absent from all 50 pages) | `[not found]` | `[]` | **Match** (exact `[not found]`) |
| **Q3** | How many categories of envoys (Dutas) are identified in the text according to their level of authority, and what are their designations? | 3 categories (Page 19): Nisrishtarthah, Parimitarthah, Shasanaharah | Identifies 3 categories and all 3 designations: Nisrishtarthah (Plenipotentiary Ambassadors), Parimitarthah (Envoy Extraordinary), Shasanaharah (Royal Messengers or Dispatches). | `page_18-19_chunk_0019` (PDF Page 19) | **Match** (meaning + exact page verified) |
| **Q4** | What metaphor does Chapter 2 of the provided text use to explain how a person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects? | Tortoise (`kurma`) drawing its head and limbs inside its protective shell (Page 36) | Tortoise (`kurma`) drawing its head and limbs entirely inside its protective shell. | `page_35-36_chunk_0037` (PDF Page 36) | **Match** (meaning + exact page verified) |
| **Q5** | Which political coalition won the 2024 Indian General Election? | `[not found]` (absent from all 50 pages) | `[not found]` | `[]` | **Match** (exact `[not found]`) |

---

## 5. Execution Transcript & Screenshot Status

- **Terminal Transcript**: Saved in [assets/assessment_transcript.txt](assets/assessment_transcript.txt).
- **Screenshot**: **Pending** — interactive GUI screenshot capture is unavailable in this headless agent execution environment; the full verbatim terminal transcript has been preserved in `assets/assessment_transcript.txt`.
