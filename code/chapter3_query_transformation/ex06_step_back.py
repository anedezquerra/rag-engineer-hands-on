"""Chapter 3 - Mini-Project 3.6: Step-back prompting.

Ask a broader background question first, retrieve the general policy, then use
it as context for the specific question.

Run:  python -m chapter3_query_transformation.ex06_step_back
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from common import build_vectorstore, get_llm


def main() -> None:
    llm = get_llm()
    vectorstore = build_vectorstore()

    step_back = (
        ChatPromptTemplate.from_template(
            "Given the specific question below, write a broader background question "
            "whose answer provides useful context:\n{question}"
        )
        | llm
        | StrOutputParser()
    )

    broad_q = step_back.invoke(
        {"question": "Can a contractor expense a business-class flight?"}
    )
    print("Step-back question:", broad_q)
    context = vectorstore.similarity_search(broad_q, k=4)  # retrieve the general policy first
    for d in context:
        print("-", d.page_content[:80].replace("\n", " "))


if __name__ == "__main__":
    main()
