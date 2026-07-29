"""Chapter 6 - Mini-Project 6.2: LLM relevance grader.

Filter retrieved documents through an LLM that judges each one's relevance,
using structured output for a reliable boolean.

Run:  python -m chapter6_agentic_rag.ex02_document_grader
"""
from pydantic import BaseModel, Field

from chapter6_agentic_rag._shared import retriever
from common import get_llm


class Grade(BaseModel):
    relevant: bool = Field(description="Is this document relevant to the question?")


grader = get_llm().with_structured_output(Grade)


def grade_documents(state):
    kept = [
        d
        for d in state["documents"]
        if grader.invoke(
            f"Q: {state['question']}\nDoc: {d.page_content}"
        ).relevant
    ]
    return {"documents": kept, "question": state["question"]}


if __name__ == "__main__":
    question = "What is the refund window?"
    state = {"question": question, "documents": retriever.invoke(question)}
    out = grade_documents(state)
    print(f"Kept {len(out['documents'])} of {len(state['documents'])} documents")
