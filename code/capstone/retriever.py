"""Retrieval: a hybrid (dense + sparse) candidate pool refined by a
cross-encoder re-ranker.

This mirrors Chapter 4: fast hybrid search casts a wide net (top ``pool``),
then a Flashrank cross-encoder re-ranks and keeps only the ``top_n`` most
relevant chunks so the generator sees a small, high-precision context.
"""
from __future__ import annotations

from langchain.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

from .ingest import chunk, load_corpus, load_index

POOL_K = 20
TOP_N = 5


def build_hybrid_retriever(pool_k: int = POOL_K) -> EnsembleRetriever:
    """Combine sparse BM25 and dense FAISS retrieval into one candidate pool."""
    splits = chunk(load_corpus())

    bm25 = BM25Retriever.from_documents(splits)
    bm25.k = pool_k

    dense = load_index().as_retriever(search_kwargs={"k": pool_k})

    return EnsembleRetriever(retrievers=[bm25, dense], weights=[0.4, 0.6])


def build_retriever(pool_k: int = POOL_K, top_n: int = TOP_N):
    """Return the hybrid retriever wrapped in a cross-encoder re-ranker."""
    from langchain.retrievers.document_compressors import FlashrankRerank

    base = build_hybrid_retriever(pool_k=pool_k)
    reranker = FlashrankRerank(top_n=top_n)
    return ContextualCompressionRetriever(
        base_compressor=reranker, base_retriever=base
    )


if __name__ == "__main__":
    retriever = build_retriever()
    hits = retriever.invoke("What is the refund window?")
    for i, doc in enumerate(hits, 1):
        source = doc.metadata.get("source", "?")
        print(f"[{i}] ({source}) {doc.page_content[:120]}...")
