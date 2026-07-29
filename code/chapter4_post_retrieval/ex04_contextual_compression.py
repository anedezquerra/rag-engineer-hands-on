"""Chapter 4 - Mini-Project 4.4: Contextual compression with an LLM extractor.

Strip each retrieved chunk down to only the sentences relevant to the query,
shrinking the prompt and cutting noise.

Run:  python -m chapter4_post_retrieval.ex04_contextual_compression
"""
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

from common import build_vectorstore, get_llm


def main() -> None:
    faiss_retriever = build_vectorstore().as_retriever(search_kwargs={"k": 4})
    compressor = LLMChainExtractor.from_llm(get_llm())
    compressed = ContextualCompressionRetriever(
        base_compressor=compressor, base_retriever=faiss_retriever
    )
    docs = compressed.invoke("What is the escalation path for outages?")
    for d in docs:
        print("-", d.page_content[:120].replace("\n", " "))


if __name__ == "__main__":
    main()
