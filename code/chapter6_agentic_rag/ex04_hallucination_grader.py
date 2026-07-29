"""Chapter 6 - Mini-Project 6.4: Hallucination grading (Self-RAG style).

After generation, check that the answer is (a) grounded in the context and
(b) actually answers the question; otherwise regenerate.

Run:  python -m chapter6_agentic_rag.ex04_hallucination_grader
"""
from pydantic import BaseModel, Field

from chapter6_agentic_rag._shared import generate_answer, retriever
from common import get_llm


class AnswerCheck(BaseModel):
    grounded: bool = Field(description="Is the answer supported by the context?")
    addresses: bool = Field(description="Does it answer the question?")


checker = get_llm().with_structured_output(AnswerCheck)


def verify(state):
    res = checker.invoke(
        f"Context: {state['documents']}\nAnswer: {state['generation']}"
    )
    return "end" if res.grounded and res.addresses else "regenerate"


if __name__ == "__main__":
    question = "What is the refund window?"
    docs = retriever.invoke(question)
    state = {
        "question": question,
        "documents": docs,
        "generation": generate_answer(docs, question),
    }
    print("answer:", state["generation"])
    print("verdict:", verify(state))
