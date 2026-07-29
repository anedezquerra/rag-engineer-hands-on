"""Chapter 6 - Mini-Project 6.1: A minimal agentic RAG graph with LangGraph.

Models RAG as a state machine: retrieve -> grade_documents -> generate. This is
the skeleton the later mini-projects extend with grading, branching, and loops.

Prereq:  pip install langgraph

Run:  python -m chapter6_agentic_rag.ex01_langgraph_pipeline
"""
from typing import List, TypedDict

from langgraph.graph import END, StateGraph

from chapter6_agentic_rag._shared import generate_answer, retriever


class GraphState(TypedDict):
    question: str
    generation: str
    documents: List


def retrieve(state):
    docs = retriever.invoke(state["question"])
    return {"documents": docs, "question": state["question"]}


def grade_documents(state):
    # Simplified: real grading happens in ex02_document_grader.py
    return state


def generate(state):
    answer = generate_answer(state["documents"], state["question"])
    return {"generation": answer}


def build_app():
    workflow = StateGraph(GraphState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_edge("grade_documents", "generate")
    workflow.add_edge("generate", END)
    return workflow.compile()


if __name__ == "__main__":
    app = build_app()
    result = app.invoke({"question": "What is the refund window?"})
    print(result["generation"])
