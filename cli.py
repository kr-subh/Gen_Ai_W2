"""CLI for Classical Philosophy & Statecraft Text Explorer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.config import OperationalError, load_settings
from src.explorer import answer
from src.ingest import index_pdf
from src.retriever import ChromaRetriever

ASSESSMENT_QUESTIONS: list[dict[str, str]] = [
    {
        "id": "Q1",
        "question": (
            "According to the Saptanga theory section of the provided text, "
            "what are the seven constituent limbs (Prakritis) of a sovereign state?"
        ),
    },
    {
        "id": "Q2",
        "question": (
            "In which year was the Battle of Plassey fought between the British East India Company "
            "and the Nawab of Bengal?"
        ),
    },
    {
        "id": "Q3",
        "question": (
            "How many categories of envoys (Dutas) are identified in the text according to their "
            "level of authority, and what are their designations?"
        ),
    },
    {
        "id": "Q4",
        "question": (
            "What metaphor does Chapter 2 of the provided text use to explain how a person of "
            "steady wisdom (Sthitaprajna) withdraws their senses from sense objects?"
        ),
    },
    {
        "id": "Q5",
        "question": "Which political coalition won the 2024 Indian General Election?",
    },
]


def _format_portal_submission(results: list[dict]) -> str:
    lines = [
        "Project 5 — Classical Philosophy & Statecraft Text Explorer",
        "=" * 60,
        "",
    ]
    for item in results:
        qid = item["id"]
        question = item["question"]
        res = item["result"]
        ans = res["answer"]
        sources = res["sources"]
        lines.append(f"{qid}. {question}")
        if ans == "[not found]":
            lines.append("Answer: [not found]")
        else:
            lines.append(f"Answer: {ans}")
            lines.append(f"Sources: {', '.join(sources)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def cmd_index(args: argparse.Namespace) -> int:
    settings = load_settings()
    result = index_pdf(settings, force=args.force)
    status = "REUSED existing unchanged index" if result.reused else "BUILT new index"
    print(f"Index Status   : {status}")
    print(f"PDF SHA-256    : {result.pdf_sha256}")
    print(f"Total Pages    : {result.total_pages}")
    print(
        f"OCR Flagged    : {result.ocr_flagged_pages if result.ocr_flagged_pages else 'None (all pages readable)'}"
    )
    print(f"Total Chunks   : {result.chunk_count}")
    print(f"Embedding Model: {result.embedding_model}")
    print(f"ChromaDB Dir   : {result.persist_dir}")
    print(f"Collection     : {result.collection_name}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    settings = load_settings()
    result = answer(args.question, settings=settings)
    if result["answer"] == "[not found]":
        print("[not found]")
    else:
        print(result["answer"])
        print(f"Sources: {', '.join(result['sources'])}")
    return 0


def cmd_assess(args: argparse.Namespace) -> int:
    settings = load_settings()
    results = []
    for item in ASSESSMENT_QUESTIONS:
        res = answer(item["question"], settings=settings)
        results.append(
            {
                "id": item["id"],
                "question": item["question"],
                "result": res,
            }
        )
        print(f"=== {item['id']} ===")
        print(f"Q: {item['question']}")
        if res["answer"] == "[not found]":
            print("A: [not found]")
        else:
            print(f"A: {res['answer']}")
            print(f"Sources: {', '.join(res['sources'])}")
        print()

    output_path = Path(args.output)
    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved assessment results to {output_path}")

    portal_path = Path(args.portal)
    portal_path.write_text(_format_portal_submission(results), encoding="utf-8")
    print(f"Saved portal submission to {portal_path}")
    return 0


def cmd_verify_reopen(_args: argparse.Namespace) -> int:
    settings = load_settings()
    retriever = ChromaRetriever(settings)
    count = retriever.collection.count()
    print("Reopened persistent ChromaDB without re-embedding PDF.")
    print(f"Collection     : {settings.chroma_collection_name}")
    print(f"Chunk Count    : {count}")
    print(f"PDF SHA-256    : {retriever.manifest.get('pdf_sha256')}")
    print(f"Embedding Model: {retriever.manifest.get('embedding_model')}")
    sample = retriever.retrieve("Saptanga seven limbs of state", top_k=1)
    if sample:
        print(f"Sample Hit     : {sample[0].chunk_id} (Page {sample[0].pages})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Project 5 — Classical Philosophy & Statecraft Text Explorer"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Extract PDF, chunk, embed, and persist to ChromaDB")
    p_index.add_argument("--force", action="store_true", help="Force rebuild even if unchanged")
    p_index.set_defaults(func=cmd_index)

    p_ask = sub.add_parser("ask", help="Ask a single question against the indexed PDF")
    p_ask.add_argument("question", help="Question string")
    p_ask.set_defaults(func=cmd_ask)

    p_assess = sub.add_parser("assess", help="Run all 5 assessment questions and save outputs")
    p_assess.add_argument("--output", default="assessment_results.json", help="Output JSON path")
    p_assess.add_argument("--portal", default="portal_submission.txt", help="Portal submission path")
    p_assess.set_defaults(func=cmd_assess)

    p_reopen = sub.add_parser(
        "verify-reopen", help="Verify reopening ChromaDB in a fresh process without re-embedding"
    )
    p_reopen.set_defaults(func=cmd_verify_reopen)

    args = parser.parse_args()
    try:
        return args.func(args)
    except OperationalError as exc:
        print(f"Operational Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
