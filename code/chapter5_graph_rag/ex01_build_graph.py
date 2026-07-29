"""Chapter 5 - Mini-Project 5.1: Build a knowledge graph and query it.

Extract (entity)-[relation]->(entity) triples with an LLM, load them into Neo4j,
then answer questions over the graph.

Prereq:  running Neo4j + pip install langchain-experimental neo4j

Run:  python -m chapter5_graph_rag.ex01_build_graph
"""
from langchain.chains import GraphQAChain

from chapter5_graph_rag._shared import build_graph_documents, get_graph
from common import get_llm


def main() -> None:
    graph = get_graph()

    graph_documents = build_graph_documents()
    graph.add_graph_documents(graph_documents)

    chain = GraphQAChain.from_llm(get_llm(), graph=graph, verbose=True)
    print(chain.run("Which entities are related to Project Alpha?"))


if __name__ == "__main__":
    main()
