"""Chapter 6 - Mini-Project 6.5: Corrective RAG (CRAG) web fallback.

When local retrieval comes back empty, fall back to a live web search so the
agent can still answer.

Prereq:  pip install langchain-community  and set TAVILY_API_KEY in .env

Run:  python -m chapter6_agentic_rag.ex05_crag_web_fallback
"""
from langchain_community.tools import TavilySearchResults

from chapter6_agentic_rag._shared import retriever

web_search = TavilySearchResults(k=3)


def corrective(state):
    if not state["documents"]:  # graded empty -> go external
        hits = web_search.invoke(state["question"])
        return {"documents": hits, "question": state["question"]}
    return state


if __name__ == "__main__":
    # Force the empty-docs branch to demonstrate the web fallback.
    question = "What is the current weather in Paris?"
    state = {"question": question, "documents": []}
    out = corrective(state)
    print(f"Fell back to web search, got {len(out['documents'])} results")
