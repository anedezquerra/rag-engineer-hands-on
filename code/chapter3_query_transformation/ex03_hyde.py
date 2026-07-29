"""Chapter 3 - Mini-Project 3.3: HyDE (Hypothetical Document Embeddings).

Generate a hypothetical answer, then embed THAT (not the terse question) to
retrieve semantically closer passages.

Run:  python -m chapter3_query_transformation.ex03_hyde
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from common import build_vectorstore, get_llm


def main() -> None:
    llm = get_llm()
    vectorstore = build_vectorstore()

    hyde_prompt = ChatPromptTemplate.from_template(
        "Write a short passage that would answer this question:\n{question}"
    )
    generate_doc = hyde_prompt | llm | StrOutputParser()

    hypothetical = generate_doc.invoke({"question": "What is the refund window?"})
    docs = vectorstore.similarity_search(hypothetical, k=4)  # embed the answer, not the query
    for d in docs:
        print("-", d.page_content[:80].replace("\n", " "))


if __name__ == "__main__":
    main()
