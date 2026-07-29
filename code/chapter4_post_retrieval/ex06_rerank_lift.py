"""Chapter 4 - Mini-Project 4.6: Measure the lift from re-ranking.

Compare hit_rate with and without the re-ranker to justify the extra latency.

Prereq:  pip install flashrank

Run:  python -m chapter4_post_retrieval.ex06_rerank_lift
"""
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_community.document_compressors import FlashrankRerank

from common import hit_rate, labeled_pairs
from chapter4_post_retrieval._shared import build_ensemble


def main() -> None:
    base = build_ensemble()
    compressor = FlashrankRerank(top_n=4)
    reranked = ContextualCompressionRetriever(
        base_compressor=compressor, base_retriever=base
    )

    print("no rerank:", round(hit_rate(base, labeled_pairs), 3))
    print("rerank:   ", round(hit_rate(reranked, labeled_pairs), 3))


if __name__ == "__main__":
    main()
