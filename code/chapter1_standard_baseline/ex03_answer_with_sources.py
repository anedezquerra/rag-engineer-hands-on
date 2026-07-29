"""Chapter 1 - Return the answer together with its source documents.

Run:  python -m chapter1_standard_baseline.ex03_answer_with_sources
"""
from common import build_rag_chain, build_vectorstore


def main() -> None:
    retriever = build_vectorstore().as_retriever(search_kwargs={"k": 3})
    rag_chain = build_rag_chain(retriever)

    response = rag_chain.invoke({"input": "What is the refund policy?"})
    print(response["answer"])
    print("\nSources:")
    for doc in response["context"]:
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        print(f"  - {src} (page {page})")


if __name__ == "__main__":
    main()

