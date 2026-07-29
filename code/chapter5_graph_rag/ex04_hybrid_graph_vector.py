"""Chapter 5 - Mini-Project 5.4: Hybrid graph + vector retrieval.

Add embeddings to graph nodes so you can combine semantic similarity with graph
structure.

Prereq:  running Neo4j with a "Chunk" node label carrying a "text" property

Run:  python -m chapter5_graph_rag.ex04_hybrid_graph_vector
"""
import os

from langchain_community.vectorstores import Neo4jVector

from common import get_embeddings


def main() -> None:
    vector_index = Neo4jVector.from_existing_graph(
        get_embeddings(),
        url=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        username=os.getenv("NEO4J_USERNAME", "neo4j"),
        password=os.getenv("NEO4J_PASSWORD", "password"),
        node_label="Chunk",
        text_node_properties=["text"],
        embedding_node_property="embedding",
    )
    semantic_hits = vector_index.similarity_search("late submission penalty", k=4)
    for d in semantic_hits:
        print("-", d.page_content[:80].replace("\n", " "))


if __name__ == "__main__":
    main()
