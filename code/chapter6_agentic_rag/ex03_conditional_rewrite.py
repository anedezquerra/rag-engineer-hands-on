"""Chapter 6 - Mini-Project 6.3: Conditional query rewriting (self-correction).

If grading removes every document, branch to a rewrite node and loop back to
retrieve; otherwise proceed to generate.

Prereq:  pip install langgraph

Run:  python -m chapter6_agentic_rag.ex03_conditional_rewrite
"""
from typing import List, TypedDict

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph

from chapter6_agentic_rag._shared import generate_answer, retriever
from chapter6_agentic_rag.ex02_document_grader import grade_documents
from common import get_llm


class GraphState(TypedDict):
    question: str
    generation: str
    documents: List
    tries: int


_rewrite = (
    ChatPromptTemplate.from_template(
        "Rewrite this question to be clearer for document retrieval:\n{question}"
    )
    | get_llm()
    | StrOutputParser()
)


def retrieve(state):
    return {"documents": retriever.invoke(state["question"]), "question": state["question"],
            "tries": state.get("tries", 0)}


def rewrite_query(state):
    return {"question": _rewrite.invoke({"question": state["question"]}),
            "tries": state.get("tries", 0) + 1}


def generate(state):
    return {"generation": generate_answer(state["documents"], state["question"])}


def decide(state):
    # Stop looping after 2 rewrites to avoid infinite cycles.
    if len(state["documents"]) == 0 and state.get("tries", 0) < 2:
        return "rewrite"
    return "generate"


def build_app():
    wf = StateGraph(GraphState)
    wf.add_node("retrieve", retrieve)
    wf.add_node("grade_documents", grade_documents)
    wf.add_node("rewrite_query", rewrite_query)
    wf.add_node("generate", generate)

    wf.set_entry_point("retrieve")
    wf.add_edge("retrieve", "grade_documents")
    wf.add_conditional_edges(
        "grade_documents", decide,
        {"rewrite": "rewrite_query", "generate": "generate"},
    )
    wf.add_edge("rewrite_query", "retrieve")  # loop back
    wf.add_edge("generate", END)
    return wf.compile()


if __name__ == "__main__":
    print(build_app().invoke({"question": "refund window?"})["generation"])
