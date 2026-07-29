"""Chapter 4 - Mini-Project 4.5: Beat "lost in the middle" with reordering.

LLMs attend best to the start and end of the context. LongContextReorder moves
the most relevant docs to the edges.

Run:  python -m chapter4_post_retrieval.ex05_long_context_reorder
"""
from langchain_community.document_transformers import LongContextReorder

from common import build_vectorstore


def main() -> None:
    retriever = build_vectorstore().as_retriever(search_kwargs={"k": 6})
    ranked_docs = retriever.invoke("What is the outage escalation path?")

    reordering = LongContextReorder()
    reordered_docs = reordering.transform_documents(ranked_docs)  # best items to the edges

    for i, d in enumerate(reordered_docs):
        print(i, d.page_content[:70].replace("\n", " "))


if __name__ == "__main__":
    main()
