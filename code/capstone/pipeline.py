"""Conversational pipeline: history-aware retrieval plus grounded, cited
generation that refuses to answer when the evidence is absent.

Wraps everything in a small ``DocuMind`` class that keeps chat history so
follow-up questions ("and what about interns?") resolve correctly.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from common import get_llm
from .retriever import build_retriever

CONTEXTUALIZE_PROMPT = (
    "Given the chat history and the latest user question, which might reference "
    "context in the chat history, formulate a standalone question that can be "
    "understood without the chat history. Do NOT answer it, just reformulate it "
    "if needed and otherwise return it as is."
)

ANSWER_PROMPT = (
    "You are DocuMind, an assistant for question-answering over a document "
    "collection. Use ONLY the following retrieved context to answer the "
    "question. If the answer is not in the context, say you don't know rather "
    "than guessing. Cite the source of each fact you use.\n\n{context}"
)


def format_citations(docs: List[Document]) -> List[str]:
    """Produce human-readable citations from retrieved-document metadata."""
    citations = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        label = f"{source}" if page is None else f"{source} p.{page}"
        if label not in citations:
            citations.append(label)
    return citations


class DocuMind:
    """A stateful, conversational RAG assistant."""

    def __init__(self) -> None:
        llm = get_llm()
        retriever = build_retriever()

        from langchain.chains import (
            create_history_aware_retriever,
            create_retrieval_chain,
        )
        from langchain.chains.combine_documents import create_stuff_documents_chain

        contextualize_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", CONTEXTUALIZE_PROMPT),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )
        history_aware = create_history_aware_retriever(
            llm, retriever, contextualize_prompt
        )

        answer_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", ANSWER_PROMPT),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )
        qa_chain = create_stuff_documents_chain(llm, answer_prompt)
        self._chain = create_retrieval_chain(history_aware, qa_chain)
        self._history: List[Tuple[str, str]] = []

    def ask(self, question: str) -> Dict[str, object]:
        """Answer a question, updating conversation history."""
        from langchain_core.messages import AIMessage, HumanMessage

        history_msgs = []
        for user, ai in self._history:
            history_msgs.append(HumanMessage(content=user))
            history_msgs.append(AIMessage(content=ai))

        result = self._chain.invoke(
            {"input": question, "chat_history": history_msgs}
        )
        answer = result["answer"]
        self._history.append((question, answer))
        return {
            "answer": answer,
            "citations": format_citations(result.get("context", [])),
        }

    def reset(self) -> None:
        """Clear the conversation history."""
        self._history.clear()
