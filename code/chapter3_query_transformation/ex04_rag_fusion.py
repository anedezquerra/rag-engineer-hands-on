"""Chapter 3 - Mini-Project 3.4: RAG-Fusion with Reciprocal Rank Fusion (RRF).

Run several query variants, then fuse their ranked lists with RRF so documents
that rank well across variants float to the top.

Run:  python -m chapter3_query_transformation.ex04_rag_fusion
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from common import build_vectorstore, get_llm


def reciprocal_rank_fusion(ranked_lists, k=60):
    scores = {}
    for docs in ranked_lists:
        for rank, doc in enumerate(docs):
            scores[doc.page_content] = scores.get(doc.page_content, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


def generate_variants(query: str, llm, n: int = 4):
    prompt = ChatPromptTemplate.from_template(
        "Generate {n} different search queries for: {query}\nOne per line."
    )
    text = (prompt | llm | StrOutputParser()).invoke({"n": n, "query": query})
    return [q.strip("- ").strip() for q in text.splitlines() if q.strip()]


def main() -> None:
    llm = get_llm()
    vectorstore = build_vectorstore()
    query = "How do I appeal a rejected expense?"

    variants = generate_variants(query, llm)
    lists = [vectorstore.similarity_search(v, k=5) for v in variants]
    fused = reciprocal_rank_fusion(lists)

    for content in fused[:4]:
        print("-", content[:80].replace("\n", " "))


if __name__ == "__main__":
    main()
