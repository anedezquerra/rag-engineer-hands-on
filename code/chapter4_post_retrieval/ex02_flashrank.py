"""Chapter 4 - Mini-Project 4.2: Local re-ranking with FlashRank.

A fast, dependency-light cross-encoder re-ranker that runs on CPU with no API
key - a drop-in alternative to Cohere.

Prereq:  pip install flashrank

Run:  python -m chapter4_post_retrieval.ex02_flashrank
"""
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_community.document_compressors import FlashrankRerank

from chapter4_post_retrieval._shared import build_ensemble


def main() -> None:
    ensemble_retriever = build_ensemble()
    compressor = FlashrankRerank(top_n=4)
    reranked = ContextualCompressionRetriever(
        base_compressor=compressor, base_retriever=ensemble_retriever
    )
    docs = reranked.invoke("What caused the late submission penalty?")
    for d in docs:
        print("-", d.page_content[:80].replace("\n", " "))


if __name__ == "__main__":
    main()
