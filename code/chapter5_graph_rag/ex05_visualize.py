"""Chapter 5 - Mini-Project 5.5: Visualize the knowledge graph with pyvis.

Renders an interactive HTML graph you can open in a browser. This one needs NO
Neo4j - it draws straight from the extracted graph documents.

Prereq:  pip install pyvis

Run:  python -m chapter5_graph_rag.ex05_visualize
Output:  graph.html
"""
from pyvis.network import Network

from chapter5_graph_rag._shared import build_graph_documents


def main() -> None:
    graph_documents = build_graph_documents()

    net = Network(height="600px", directed=True)
    for doc in graph_documents:
        for node in doc.nodes:
            net.add_node(node.id, label=node.id, title=node.type)
        for rel in doc.relationships:
            net.add_edge(rel.source.id, rel.target.id, title=rel.type)
    net.show("graph.html", notebook=False)
    print("Wrote graph.html")


if __name__ == "__main__":
    main()
