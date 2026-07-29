"""Chapter 4 - Mini-Project 4.1: Hybrid search + Cohere re-ranking.

Blend BM25 + vector retrieval, then re-rank the merged pool with a cross-encoder
(Cohere) and keep the top few.

Prereq:  pip install langchain-cohere   and set COHERE_API_KEY in .env
Tip: no Cohere key? See ex02_flashrank.py for a fully local re-ranker.

Run:  python -m chapter4_post_retrieval.ex01_hybrid_rerank
"""
import os

from langchain.retrievers.contextual_compression import ContextualCompressionRetriever

from chapter4_post_retrieval._shared import build_ensemble


def main() -> None:
    ensemble_retriever = build_ensemble(weights=(0.5, 0.5))

    from langchain_cohere import CohereRerank

    compressor = CohereRerank(
        cohere_api_key=os.getenv("COHERE_API_KEY"), model="rerank-english-v3.0", top_n=4
    )
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor, base_retriever=ensemble_retriever
    )

    best_docs = compression_retriever.invoke("Tell me about the late submission penalty.")
    for d in best_docs:
        print("-", d.page_content[:80].replace("\n", " "))


if __name__ == "__main__":
    main()
