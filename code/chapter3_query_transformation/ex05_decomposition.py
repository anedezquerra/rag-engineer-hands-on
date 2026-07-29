"""Chapter 3 - Mini-Project 3.5: Query decomposition.

Break a complex, multi-part question into independent sub-questions and answer
each with the base RAG chain.

Run:  python -m chapter3_query_transformation.ex05_decomposition
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from common import build_rag_chain, build_vectorstore, get_llm


def main() -> None:
    llm = get_llm()
    rag_chain = build_rag_chain(build_vectorstore().as_retriever(search_kwargs={"k": 3}))

    decompose = (
        ChatPromptTemplate.from_template(
            "Break this question into 2-3 independent sub-questions, one per line:\n{question}"
        )
        | llm
        | StrOutputParser()
    )

    subqs = [
        q for q in decompose.invoke(
            {
                "question": "How do vacation and sick leave differ for interns versus full-time staff?"
            }
        ).splitlines()
        if q.strip()
    ]
    for sq in subqs:
        answer = rag_chain.invoke({"input": sq})["answer"]
        print(f"Q: {sq}\nA: {answer}\n")


if __name__ == "__main__":
    main()
