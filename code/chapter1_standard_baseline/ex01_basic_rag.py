"""Chapter 1 - Mini-Project 1.1: The baseline RAG pipeline.

Ingest -> chunk -> embed -> retrieve -> generate.

Run:  python -m chapter1_standard_baseline.ex01_basic_rag
(from the code/ folder, with your OPENAI_API_KEY set in .env)
"""
from common import build_rag_chain, build_vectorstore


def main() -> None:
    vectorstore = build_vectorstore(chunk_size=1000, chunk_overlap=200)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    rag_chain = build_rag_chain(retriever)

    response = rag_chain.invoke({"input": "What are the key policies mentioned?"})
    print(response["answer"])


if __name__ == "__main__":
    main()

