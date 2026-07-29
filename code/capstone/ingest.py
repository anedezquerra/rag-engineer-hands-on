"""Ingestion: load the corpus, chunk it with source metadata, and build a
persisted hybrid index (dense FAISS + sparse BM25).

The corpus is whatever lives in code/data/. By default that is the shipped
sample handbook; drop your own PDFs or Markdown files into data/ to index them.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common import get_embeddings

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
INDEX_DIR = Path(__file__).resolve().parent / "_index"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def load_corpus() -> List[Document]:
    """Load every supported document under data/, preserving source metadata."""
    from langchain_community.document_loaders import TextLoader

    docs: List[Document] = []
    for path in sorted(DATA_DIR.glob("**/*")):
        if path.suffix.lower() == ".pdf":
            from langchain_community.document_loaders import PyPDFLoader

            docs.extend(PyPDFLoader(str(path)).load())
        elif path.suffix.lower() in {".md", ".markdown", ".txt"}:
            loaded = TextLoader(str(path), encoding="utf-8").load()
            for d in loaded:
                d.metadata.setdefault("source", path.name)
            docs.extend(loaded)
    if not docs:
        raise FileNotFoundError(f"No .pdf/.md/.txt documents found under {DATA_DIR}")
    return docs


def chunk(docs: List[Document]) -> List[Document]:
    """Split documents into retrieval-sized chunks, keeping source metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_documents(docs)


def build_index(persist: bool = True) -> FAISS:
    """Build the dense FAISS index over the chunked corpus and optionally persist it."""
    splits = chunk(load_corpus())
    store = FAISS.from_documents(splits, get_embeddings())
    if persist:
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        store.save_local(str(INDEX_DIR))
    return store


def load_index() -> FAISS:
    """Load the persisted FAISS index, building it on first run."""
    if (INDEX_DIR / "index.faiss").exists():
        return FAISS.load_local(
            str(INDEX_DIR), get_embeddings(), allow_dangerous_deserialization=True
        )
    return build_index(persist=True)


if __name__ == "__main__":
    store = build_index(persist=True)
    print(f"Indexed corpus into {INDEX_DIR}")
