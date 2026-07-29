"""Chapter 2 - Mini-Project 2.2: Semantic chunking.

Split where the meaning shifts (embedding distance spikes) instead of at a fixed
character count.

Prereq:  pip install langchain-experimental

Run:  python -m chapter2_advanced_chunking.ex02_semantic_chunking
"""
from langchain_experimental.text_splitter import SemanticChunker

from common import get_embeddings, load_sample_docs


def main() -> None:
    docs = load_sample_docs()
    splitter = SemanticChunker(
        get_embeddings(),
        breakpoint_threshold_type="percentile",  # split at the 95th percentile of distance
    )
    semantic_chunks = splitter.split_documents(docs)
    print(f"Produced {len(semantic_chunks)} semantic chunks")
    for c in semantic_chunks[:3]:
        print("---", c.page_content[:160])


if __name__ == "__main__":
    main()
