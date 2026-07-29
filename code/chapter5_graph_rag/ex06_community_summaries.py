"""Chapter 5 - Mini-Project 5.6: Community summaries (GraphRAG-style).

Group related nodes into communities, summarize each with the LLM, then answer
global questions by aggregating the relevant summaries.

Here we approximate "communities" by grouping nodes by type (no Neo4j GDS
required) so the example runs end to end.

Run:  python -m chapter5_graph_rag.ex06_community_summaries
"""
from collections import defaultdict

from chapter5_graph_rag._shared import build_graph_documents
from common import get_llm


def detect_communities(graph_documents):
    """Toy community detection: cluster node ids by their type."""
    communities = defaultdict(set)
    for doc in graph_documents:
        for node in doc.nodes:
            communities[node.type].add(node.id)
    return {cid: sorted(members) for cid, members in communities.items()}


def main() -> None:
    llm = get_llm()
    communities = detect_communities(build_graph_documents())

    summaries = {
        cid: llm.invoke(f"Summarize this group of {cid} entities: {members}").content
        for cid, members in communities.items()
    }
    for cid, summary in summaries.items():
        print(f"[{cid}] {summary}\n")


if __name__ == "__main__":
    main()
