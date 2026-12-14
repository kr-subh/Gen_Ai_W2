"""Lightweight local web server for Classical Philosophy & Statecraft Text Explorer."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src.config import OperationalError, load_settings
from src.explorer import answer
from src.retriever import ChromaRetriever

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Classical Philosophy &amp; Statecraft Text Explorer</title>
  <style>
    :root {
      --bg: #0f1419;
      --surface: #18202a;
      --surface-2: #1f2937;
      --border: #2d3748;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #d97706;
      --accent-soft: rgba(217, 119, 6, 0.15);
      --ok: #10b981;
      --warn: #f59e0b;
      --err: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
    }
    .container {
      max-width: 960px;
      margin: 0 auto;
      padding: 2rem 1.25rem 4rem;
    }
    header {
      border-bottom: 1px solid var(--border);
      padding-bottom: 1.25rem;
      margin-bottom: 1.75rem;
    }
    h1 {
      margin: 0 0 0.4rem;
      font-size: 1.65rem;
      font-weight: 700;
    }
    .subtitle {
      color: var(--muted);
      font-size: 0.95rem;
      margin: 0;
    }
    .status-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 0.75rem;
      margin-top: 1rem;
      font-size: 0.82rem;
    }
    .badge {
      background: var(--surface);
      border: 1px solid var(--border);
      padding: 0.3rem 0.65rem;
      border-radius: 999px;
      color: var(--muted);
    }
    .badge strong { color: var(--text); }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.25rem;
      margin-bottom: 1.5rem;
    }
    .ask-form {
      display: flex;
      gap: 0.75rem;
      flex-wrap: wrap;
    }
    input[type="text"] {
      flex: 1;
      min-width: 240px;
      padding: 0.75rem 1rem;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      font-size: 0.95rem;
    }
    input[type="text"]:focus {
      outline: 2px solid var(--accent);
      border-color: transparent;
    }
    button {
      padding: 0.75rem 1.25rem;
      border-radius: 8px;
      border: none;
      background: var(--accent);
      color: #fff;
      font-weight: 600;
      font-size: 0.95rem;
      cursor: pointer;
    }
    button:disabled { opacity: 0.6; cursor: wait; }
    .presets {
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
      margin-top: 0.9rem;
    }
    .preset-btn {
      background: var(--surface-2);
      border: 1px solid var(--border);
      color: var(--text);
      font-size: 0.8rem;
      font-weight: 500;
      padding: 0.38rem 0.7rem;
      border-radius: 6px;
    }
    .preset-btn:hover { border-color: var(--accent); }
    .result-box {
      margin-top: 1rem;
      padding: 1rem;
      border-radius: 8px;
      background: var(--bg);
      border: 1px solid var(--border);
      display: none;
    }
    .result-box.visible { display: block; }
    .answer-text { margin: 0 0 0.75rem; white-space: pre-wrap; }
    .sources { display: flex; flex-wrap: wrap; gap: 0.4rem; }
    .source-chip {
      background: var(--accent-soft);
      color: #fbbf24;
      border: 1px solid rgba(217, 119, 6, 0.35);
      padding: 0.2rem 0.55rem;
      border-radius: 6px;
      font-size: 0.8rem;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .not-found {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      color: var(--warn);
      font-weight: 600;
    }
    .error-text { color: var(--err); }
    .assess-item {
      border-top: 1px solid var(--border);
      padding: 1rem 0;
    }
    .assess-item:first-child { border-top: none; padding-top: 0; }
    .assess-q { font-weight: 600; margin-bottom: 0.4rem; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Project 5 — Classical Philosophy &amp; Statecraft Text Explorer</h1>
      <p class="subtitle">Evidence-grounded RAG over the 50-page Arthashastra &amp; Gita Compendium</p>
      <div class="status-bar" id="statusBar">
        <span class="badge">Loading index status...</span>
      </div>
    </header>

    <section class="card">
      <form class="ask-form" id="askForm">
        <input id="questionInput" type="text" placeholder="Ask a question grounded in the compendium..." required />
        <button id="askBtn" type="submit">Ask</button>
      </form>
      <div class="presets">
        <button type="button" class="preset-btn" data-q="According to the Saptanga theory section of the provided text, what are the seven constituent limbs (Prakritis) of a sovereign state?">Q1: Saptanga Theory</button>
        <button type="button" class="preset-btn" data-q="In which year was the Battle of Plassey fought between the British East India Company and the Nawab of Bengal?">Q2: Battle of Plassey</button>
        <button type="button" class="preset-btn" data-q="How many categories of envoys (Dutas) are identified in the text according to their level of authority, and what are their designations?">Q3: Envoys (Dutas)</button>
        <button type="button" class="preset-btn" data-q="What metaphor does Chapter 2 of the provided text use to explain how a person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects?">Q4: Sthitaprajna Metaphor</button>
        <button type="button" class="preset-btn" data-q="Which political coalition won the 2024 Indian General Election?">Q5: 2024 Election</button>
      </div>
      <div class="result-box" id="resultBox"></div>
    </section>

    <section class="card">
      <h2 style="margin-top:0;font-size:1.15rem;">Saved Assessment Results (Q1–Q5)</h2>
      <div id="assessmentList">Loading saved assessment results...</div>
    </section>
  </div>

  <script>
    async function loadStatus() {
      const bar = document.getElementById("statusBar");
      try {
        const res = await fetch("/api/status");
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Failed to load status");
        bar.innerHTML = `
          <span class="badge">Collection: <strong>${data.collection}</strong></span>
          <span class="badge">Chunks: <strong>${data.chunk_count}</strong></span>
          <span class="badge">Embeddings: <strong>${data.embedding_model}</strong></span>
          <span class="badge">LLM: <strong>${data.llm_provider} / ${data.llm_model}</strong></span>
        `;
      } catch (err) {
        bar.innerHTML = `<span class="badge error-text">Operational Error: ${err.message}</span>`;
      }
    }

    async function loadAssessment() {
      const container = document.getElementById("assessmentList");
      try {
        const res = await fetch("/api/assessment");
        const items = await res.json();
        if (!Array.isArray(items) || items.length === 0) {
          container.textContent = "No saved assessment_results.json found.";
          return;
        }
        container.innerHTML = items.map(item => {
          const ans = item.result.answer;
          const sources = item.result.sources || [];
          const body = ans === "[not found]"
            ? `<div class="not-found">[not found]</div>`
            : `<div class="answer-text">${ans}</div><div class="sources">${sources.map(s => `<span class="source-chip">${s}</span>`).join("")}</div>`;
          return `<div class="assess-item"><div class="assess-q">${item.id}. ${item.question}</div>${body}</div>`;
        }).join("");
      } catch (err) {
        container.innerHTML = `<span class="error-text">Failed to load assessment results: ${err.message}</span>`;
      }
    }

    async function askQuestion(question) {
      const box = document.getElementById("resultBox");
      const btn = document.getElementById("askBtn");
      btn.disabled = true;
      btn.textContent = "Thinking...";
      box.className = "result-box visible";
      box.textContent = "Retrieving passages and generating grounded answer...";
      try {
        const res = await fetch("/api/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question })
        });
        const data = await res.json();
        if (!res.ok) {
          box.innerHTML = `<div class="error-text">Operational Error: ${data.error || "Unknown error"}</div>`;
          return;
        }
        if (data.answer === "[not found]") {
          box.innerHTML = `<div class="not-found">[not found]</div>`;
        } else {
          const chips = (data.sources || []).map(s => `<span class="source-chip">${s}</span>`).join("");
          box.innerHTML = `<div class="answer-text">${data.answer}</div><div class="sources">${chips}</div>`;
        }
      } catch (err) {
        box.innerHTML = `<div class="error-text">Request failed: ${err.message}</div>`;
      } finally {
        btn.disabled = false;
        btn.textContent = "Ask";
      }
    }

    document.getElementById("askForm").addEventListener("submit", (e) => {
      e.preventDefault();
      const q = document.getElementById("questionInput").value.trim();
      if (q) askQuestion(q);
    });

    document.querySelectorAll(".preset-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        const q = btn.getAttribute("data-q");
        document.getElementById("questionInput").value = q;
        askQuestion(q);
      });
    });

    loadStatus();
    loadAssessment();
  </script>
</body>
</html>
"""


class ExplorerHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: object) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/":
            self._send_html(HTML_PAGE)
            return
        if self.path == "/api/status":
            try:
                settings = load_settings()
                retriever = ChromaRetriever(settings)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "collection": settings.chroma_collection_name,
                        "chunk_count": retriever.collection.count(),
                        "embedding_model": settings.embedding_model,
                        "llm_provider": settings.llm_provider,
                        "llm_model": settings.llm_model,
                    },
                )
            except OperationalError as exc:
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
            return
        if self.path == "/api/assessment":
            results_path = Path("assessment_results.json")
            if not results_path.exists():
                self._send_json(HTTPStatus.OK, [])
                return
            data = json.loads(results_path.read_text(encoding="utf-8"))
            self._send_json(HTTPStatus.OK, data)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:
        if self.path != "/api/ask":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8")
        try:
            payload = json.loads(raw)
            question = str(payload.get("question", "")).strip()
        except Exception:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
            return

        try:
            result = answer(question)
            self._send_json(HTTPStatus.OK, result)
        except OperationalError as exc:
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})


def main() -> None:
    host = "127.0.0.1"
    port = 8000
    server = ThreadingHTTPServer((host, port), ExplorerHandler)
    print(f"Serving Classical Philosophy & Statecraft Text Explorer at http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
