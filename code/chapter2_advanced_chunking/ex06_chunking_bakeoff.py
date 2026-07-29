"""Chapter 2 - Mini-Project 2.6: Chunking bake-off with hit_rate.

Compare retrieval quality across chunking strategies on a small labeled set.
hit_rate is defined in common/rag.py and reused in Chapter 4.

Run:  python -m chapter2_advanced_chunking.ex06_chunking_bakeoff
"""
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common import get_embeddings, hit_rate, labeled_pairs, load_sample_docs


def make_retriever(chunk_size: int, chunk_overlap: int):
    docs = load_sample_docs()
    splits = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    ).split_documents(docs)
    return FAISS.from_documents(splits, get_embeddings()).as_retriever(
        search_kwargs={"k": 4}
    )


def main() -> None:
    strategies = {
        "small": make_retriever(300, 30),
        "medium": make_retriever(800, 100),
        "large": make_retriever(1500, 200),
    }
    for name, r in strategies.items():
        print(name, round(hit_rate(r, labeled_pairs), 3))


if __name__ == "__main__":
    main()
