"""Chapter 5 - Mini-Project 5.3: Text-to-Cypher question answering.

GraphCypherQAChain writes a Cypher query from natural language, runs it, and
explains the result. validate_cypher guards against malformed queries.

Prereq:  running Neo4j populated by ex01_build_graph.py

Run:  python -m chapter5_graph_rag.ex03_text_to_cypher
"""
from langchain.chains import GraphCypherQAChain

from chapter5_graph_rag._shared import get_graph
from common import get_llm


def main() -> None:
    graph = get_graph()
    cypher_chain = GraphCypherQAChain.from_llm(
        get_llm(), graph=graph, verbose=True, validate_cypher=True,
        allow_dangerous_requests=True,
    )
    print(cypher_chain.invoke({"query": "Which people lead projects acquired by Acme Corp?"}))


if __name__ == "__main__":
    main()
