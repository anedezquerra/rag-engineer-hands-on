"""Shared helpers for Chapter 6 (Agentic RAG)."""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from common import build_vectorstore, get_llm

retriever = build_vectorstore().as_retriever(search_kwargs={"k": 3})

_gen_prompt = ChatPromptTemplate.from_template(
    "Answer the question using only the context.\n\n"
    "Context:\n{context}\n\nQuestion: {question}"
)


def generate_answer(context, question: str) -> str:
    text = "\n\n".join(getattr(d, "page_content", str(d)) for d in context)
    chain = _gen_prompt | get_llm() | StrOutputParser()
    return chain.invoke({"context": text, "question": question})
