"""Chapter 5 - Mini-Project 5.2: Schema-constrained extraction.

Restrict the LLM to an allowed set of node and relationship types so the graph
stays clean and queryable.

Run:  python -m chapter5_graph_rag.ex02_schema_constrained
"""
from chapter5_graph_rag._shared import build_graph_documents


def main() -> None:
    graph_documents = build_graph_documents(
        allowed_nodes=["Person", "Company", "Project"],
        allowed_relationships=["WORKS_AT", "ACQUIRED", "LEADS"],
    )
    for doc in graph_documents:
        for node in doc.nodes:
            print("NODE", node.type, node.id)
        for rel in doc.relationships:
            print("REL ", rel.source.id, f"-[{rel.type}]->", rel.target.id)


if __name__ == "__main__":
    main()
