"""Chapter 1 - Mini-Project 1.5: Conversational RAG with chat history.

A history-aware retriever rewrites follow-up questions into standalone queries
so pronouns like "it"/"they" resolve correctly.

Run:  python -m chapter1_standard_baseline.ex05_conversational_rag
"""
from langchain.chains import (
    create_history_aware_retriever,
    create_retrieval_chain,
)
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from common import build_vectorstore, get_llm


def main() -> None:
    llm = get_llm()
    retriever = build_vectorstore().as_retriever(search_kwargs={"k": 3})

    contextualize_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Given the chat history and the latest question, rewrite it as a "
                "standalone question. Do NOT answer it.",
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_prompt
    )

    qa_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer using the context.\n\n{context}",
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

    chat_history = []
    q1 = "What is the vacation policy?"
    r1 = rag_chain.invoke({"input": q1, "chat_history": chat_history})
    print("Q1:", q1, "\nA1:", r1["answer"], "\n")
    chat_history += [HumanMessage(content=q1), AIMessage(content=r1["answer"])]

    r2 = rag_chain.invoke(
        {"input": "Does it apply to interns?", "chat_history": chat_history}
    )
    print("Q2: Does it apply to interns?\nA2:", r2["answer"])


if __name__ == "__main__":
    main()

