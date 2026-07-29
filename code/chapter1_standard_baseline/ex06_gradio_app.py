"""Chapter 1 - Mini-Project 1.6: A minimal chat UI over the RAG pipeline.

Prereq:  pip install gradio

Run:  python -m chapter1_standard_baseline.ex06_gradio_app
Then open the local URL Gradio prints.
"""
import gradio as gr

from common import build_rag_chain, build_vectorstore

retriever = build_vectorstore().as_retriever(search_kwargs={"k": 3})
rag_chain = build_rag_chain(retriever)


def respond(message, history):
    result = rag_chain.invoke({"input": message})
    sources = "\n".join(
        f"- {d.metadata.get('source', '?')}" for d in result["context"]
    )
    return f"{result['answer']}\n\n**Sources:**\n{sources}"


if __name__ == "__main__":
    gr.ChatInterface(
        respond,
        title="Document Q&A (RAG)",
        description="Ask questions about the indexed handbook.",
    ).launch()

