# WhatsApp RAG Assistant

A WhatsApp-ready retrieval-augmented assistant that answers customer questions from a business knowledge base with citations, confidence gating, and human handoff.

Built by **Merhan Mahmoud** — Agentic AI Engineer (Python, LangChain, RAG, n8n, OpenAI API), based in 6th of October, Egypt.

## Features
- TF-IDF retrieval over chunked documents (no external vector DB required)
- Extractive, cited answers instead of unsupported generation
- Low-confidence handoff to a human agent
- Parser for WhatsApp webhook-style payloads
- Runs fully offline; swap the retriever for FAISS/Chroma in production

## Run the demo
```bash
python3 app.py
```

## Run the tests
```bash
python3 -m pytest tests/ -q
# or, without pytest installed:
python3 -c "import tests.test_app"  # import check
```

## Design notes
- **Offline-first:** the demo runs with the Python standard library only, so anyone can clone and run it in seconds. Production swaps (vector DB, LLM, search/CRM APIs) are isolated behind small classes/functions.
- **Explainable:** outputs carry citations, scores, or reasons instead of opaque answers.
- **Human in the loop:** low-confidence or risky cases are flagged for a person rather than silently automated.

## Tech
Python 3.10+ · standard library · pytest-compatible tests
