"""Shared helpers for Chapter 4 (hybrid retrieval + re-ranking)."""
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

from common import build_vectorstore, load_sample_docs
from langchain_text_splitters import RecursiveCharacterTextSplitter


def build_ensemble(weights=(0.5, 0.5), k: int = 10) -> EnsembleRetriever:
    """Combine sparse (BM25) and dense (FAISS) retrieval."""
    docs = load_sample_docs()
    splits = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50
    ).split_documents(docs)

    bm25 = BM25Retriever.from_documents(splits)
    bm25.k = k

    faiss = build_vectorstore(chunk_size=500, chunk_overlap=50).as_retriever(
        search_kwargs={"k": k}
    )
    return EnsembleRetriever(retrievers=[bm25, faiss], weights=list(weights))
