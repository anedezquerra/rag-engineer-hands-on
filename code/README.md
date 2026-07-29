# RAG Code Examples

Runnable Python companion code for **Mastering Retrieval-Augmented Generation (RAG) in Python**.
Every chapter's mini-projects live in their own package, sharing one ingestion
pipeline, sample corpus, and configuration.

## Layout

```
code/
├── requirements.txt          # all dependencies (heavy extras commented)
├── .env.example              # template — copy to .env and add real keys
├── .env                      # sample env with placeholder keys (no secrets)
├── common/                   # shared config + RAG building blocks
│   ├── config.py             # provider switch (openai / local), get_llm/get_embeddings
│   └── rag.py                # load_sample_docs, build_vectorstore, build_rag_chain, hit_rate
├── data/
│   └── sample_handbook.md    # fictional corpus so every example runs offline-friendly
├── chapter1_standard_baseline/   # ex01..ex06
├── chapter2_advanced_chunking/
├── chapter3_query_transformation/
├── chapter4_post_retrieval/
├── chapter5_graph_rag/           # needs a running Neo4j
├── chapter6_agentic_rag/         # LangGraph
├── chapter7_evaluation/          # ragas
└── capstone/                     # Chapter 8 DocuMind reference implementation
```

## Setup

```powershell
cd code
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
Copy-Item .env.example .env            # then edit .env and paste your OPENAI_API_KEY
```

The bundled `.env` already has placeholder keys so imports succeed; replace
`OPENAI_API_KEY` with a real key to make live model calls.

## Running an example

Always run from the `code/` folder using the module form (so the shared
`common` package is importable):

```powershell
python -m chapter1_standard_baseline.ex01_basic_rag
python -m chapter2_advanced_chunking.ex01_parent_document
python -m chapter7_evaluation.ex01_ragas_basics
python -m capstone.app                 # Chapter 8 capstone chat CLI (see capstone/README.md)
```

## Provider switch (OpenAI vs. fully local)

Set `LLM_PROVIDER` in `.env`:

- `openai` (default) — needs `OPENAI_API_KEY`.
- `local` — HuggingFace embeddings + a local Ollama model, no API key.
  Requires `pip install langchain-huggingface sentence-transformers langchain-ollama`
  and a running Ollama server (`ollama pull llama3.1`).

## Chapter notes

| Chapter | Extra requirements |
|---------|--------------------|
| 1 | Core only; `ex04` local stack + `ex06` Gradio are optional |
| 2 | `langchain-experimental` for semantic chunking |
| 3 | Core only |
| 4 | `rank-bm25`, `flashrank`; `ex01` optionally `langchain-cohere` + `COHERE_API_KEY` |
| 5 | Running **Neo4j** (`docker run -p 7687:7687 -e NEO4J_AUTH=neo4j/password neo4j:5`) + `langchain-experimental`, `neo4j`, `pyvis` |
| 6 | `langgraph`; `ex05`/`ex06` web tools need `TAVILY_API_KEY` |
| 7 | `ragas`, `datasets`, `pandas` |

Most scripts print to stdout. Generated artifacts (`faiss_index/`, `chroma_db/`,
`graph.html`, `eval_set.csv`) are git-ignored.
