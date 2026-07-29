"""Reusable RAG building blocks shared across chapters.

These helpers let each mini-project focus on the one technique it demonstrates
instead of re-declaring the ingestion + vector store + chain every time.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import get_embeddings, get_llm

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SAMPLE_DOC = DATA_DIR / "sample_handbook.md"


def load_sample_docs() -> List[Document]:
    """Load the sample handbook.

    The book uses PyPDFLoader("sample_handbook.pdf"); here we ship a markdown
    handbook so the examples run with no binary asset. If you drop a real
    sample_handbook.pdf into data/, this loader will prefer it.
    """
    pdf = DATA_DIR / "sample_handbook.pdf"
    if pdf.exists():
        from langchain_community.document_loaders import PyPDFLoader

        return PyPDFLoader(str(pdf)).load()

    from langchain_community.document_loaders import TextLoader

    return TextLoader(str(SAMPLE_DOC), encoding="utf-8").load()


def build_vectorstore(chunk_size: int = 1000, chunk_overlap: int = 200) -> FAISS:
    """Chunk the sample docs and build an in-memory FAISS store."""
    docs = load_sample_docs()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    splits = splitter.split_documents(docs)
    return FAISS.from_documents(splits, get_embeddings())


def build_rag_chain(retriever, llm=None):
    """Standard retrieval-augmented generation chain (Chapter 1 baseline)."""
    from langchain.chains import create_retrieval_chain
    from langchain.chains.combine_documents import create_stuff_documents_chain

    llm = llm or get_llm()
    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, say that you don't know.\n\n{context}"
    )
    prompt = ChatPromptTemplate.from_messages(
        [("system", system_prompt), ("human", "{input}")]
    )
    qa_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, qa_chain)


# A tiny labeled evaluation set: (question, string that must appear in a hit).
# Used by hit_rate() in Chapters 2 and 4.
labeled_pairs: List[Tuple[str, str]] = [
    ("What is the refund window?", "30 days"),
    ("How much parental leave do full-time employees get?", "16 weeks"),
    ("What is the penalty for late expense submission?", "10 percent"),
    ("Who leads Project Alpha?", "Maria Chen"),
    ("How many sick days do interns get?", "10 days"),
]


def hit_rate(retriever, qa_pairs=None) -> float:
    """Fraction of questions whose expected snippet appears in retrieved docs."""
    qa_pairs = qa_pairs or labeled_pairs
    hits = 0
    for question, expected in qa_pairs:
        got = retriever.invoke(question)
        if any(expected.lower() in d.page_content.lower() for d in got):
            hits += 1
    return hits / len(qa_pairs)
