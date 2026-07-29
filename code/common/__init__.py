"""Shared helpers for the RAG book code examples."""
from .config import get_llm, get_embeddings, settings
from .rag import (
    DATA_DIR,
    load_sample_docs,
    build_vectorstore,
    build_rag_chain,
    labeled_pairs,
    hit_rate,
)

__all__ = [
    "get_llm",
    "get_embeddings",
    "settings",
    "DATA_DIR",
    "load_sample_docs",
    "build_vectorstore",
    "build_rag_chain",
    "labeled_pairs",
    "hit_rate",
]
