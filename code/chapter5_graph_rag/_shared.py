"""Shared helpers for Chapter 5 (Graph RAG).

All scripts here need a running Neo4j instance. The quickest way:

    docker run -p 7474:7474 -p 7687:7687 \
        -e NEO4J_AUTH=neo4j/password neo4j:5

Then set NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD in your .env.
"""
import os

from langchain_community.graphs import Neo4jGraph
from langchain_experimental.graph_transformers import LLMGraphTransformer

from common import get_llm, load_sample_docs


def get_graph() -> Neo4jGraph:
    return Neo4jGraph(
        url=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        username=os.getenv("NEO4J_USERNAME", "neo4j"),
        password=os.getenv("NEO4J_PASSWORD", "password"),
    )


def build_graph_documents(allowed_nodes=None, allowed_relationships=None):
    """Extract nodes/relationships from the sample docs with an LLM."""
    kwargs = {}
    if allowed_nodes:
        kwargs["allowed_nodes"] = allowed_nodes
    if allowed_relationships:
        kwargs["allowed_relationships"] = allowed_relationships
    transformer = LLMGraphTransformer(llm=get_llm(), **kwargs)
    return transformer.convert_to_graph_documents(load_sample_docs())
