"""Chapter 3 - Mini-Project 3.2: Multi-query retrieval.

The LLM rewrites the question into several paraphrases; results are unioned to
improve recall.

Run:  python -m chapter3_query_transformation.ex02_multi_query
"""
from langchain.retrievers.multi_query import MultiQueryRetriever

from common import build_vectorstore, get_llm


def main() -> None:
    vectorstore = build_vectorstore()
    mq_retriever = MultiQueryRetriever.from_llm(
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        llm=get_llm(),
    )
    docs = mq_retriever.invoke("How do I appeal a rejected expense?")
    print(f"Retrieved {len(docs)} unique docs")
    for d in docs:
        print("-", d.page_content[:80].replace("\n", " "))


if __name__ == "__main__":
    main()
