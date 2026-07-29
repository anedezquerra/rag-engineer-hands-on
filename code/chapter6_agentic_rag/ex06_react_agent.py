"""Chapter 6 - Mini-Project 6.6: A ReAct agent with tools.

Give the LLM tools (internal doc search + web search) and let it decide which to
call, iterating until it can answer.

Prereq:  pip install langgraph  (+ TAVILY_API_KEY for the web tool)

Run:  python -m chapter6_agentic_rag.ex06_react_agent
"""
from langchain_community.tools import TavilySearchResults
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from chapter6_agentic_rag._shared import retriever
from common import get_llm

web_search = TavilySearchResults(k=3)


@tool
def search_docs(query: str) -> str:
    """Search the internal knowledge base."""
    return "\n".join(d.page_content for d in retriever.invoke(query))


def main() -> None:
    agent = create_react_agent(get_llm(), tools=[search_docs, web_search])
    result = agent.invoke(
        {"messages": [("user", "Compare our refund policy to the industry norm.")]}
    )
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
