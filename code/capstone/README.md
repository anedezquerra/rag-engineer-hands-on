# DocuMind — Chapter 8 Capstone Reference Implementation

A production-style RAG assistant that integrates the whole book: hybrid
retrieval + cross-encoder re-ranking (Ch. 3–4), grounded cited generation
(Ch. 1), history-aware conversation, and automated Ragas evaluation (Ch. 7).

This is a **reference skeleton** for the capstone brief in Chapter 8, not a
finished product — it is intentionally small enough to read in one sitting and
extend into your own portfolio project.

## Layout

| File | Responsibility |
|------|----------------|
| `ingest.py` | Load the corpus from `../data/`, chunk with source metadata, build + persist a FAISS index. |
| `retriever.py` | Hybrid BM25 + dense candidate pool, refined by a Flashrank cross-encoder re-ranker. |
| `pipeline.py` | `DocuMind` class: history-aware retrieval + grounded, cited generation that refuses when evidence is absent. |
| `evaluate.py` | Run the pipeline over a labeled set and report Ragas metrics. |
| `app.py` | Terminal chat CLI that shows citations. |

## Setup

From the `code/` directory (so package imports resolve):

```bash
pip install -r requirements.txt      # needs faiss-cpu, rank-bm25, flashrank, ragas
cp .env.example .env                 # then add your OPENAI_API_KEY (or set LLM_PROVIDER=local)
```

## Run

All commands run from the `code/` directory:

```bash
python -m capstone.ingest      # build and persist the index (optional; auto-built on first run)
python -m capstone.app         # start the chat CLI
python -m capstone.evaluate    # print Ragas metrics for the labeled set
```

The default corpus is the shipped `data/sample_handbook.md`; drop your own
`.pdf` / `.md` / `.txt` files into `code/data/` and re-run `capstone.ingest`.

## Suggested extensions (see Chapter 8 stretch goals)

- Swap the terminal CLI for a streaming web UI (e.g., Gradio or a REST API).
- Add query transformation (multi-query / HyDE) from Chapter 3.
- Add a Graph RAG index (Ch. 5) or an agentic self-correction loop (Ch. 6).
- Add cost/latency logging and answer caching (see the Production appendix).
