"""Chapter 1 - Persist the FAISS index so you embed once, load forever.

Run:  python -m chapter1_standard_baseline.ex02_persist_faiss
"""
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common import build_rag_chain, get_embeddings, load_sample_docs

INDEX_PATH = "faiss_index"


def build_and_save() -> None:
    docs = load_sample_docs()
    splits = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200
    ).split_documents(docs)
    vectorstore = FAISS.from_documents(splits, get_embeddings())
    vectorstore.save_local(INDEX_PATH)
    print(f"Saved index to ./{INDEX_PATH}")


def load_and_query() -> None:
    loaded = FAISS.load_local(
        INDEX_PATH,
        get_embeddings(),
        allow_dangerous_deserialization=True,  # you trust this local file
    )
    retriever = loaded.as_retriever(search_kwargs={"k": 3})
    rag_chain = build_rag_chain(retriever)
    print(rag_chain.invoke({"input": "What is the refund policy?"})["answer"])


if __name__ == "__main__":
    build_and_save()
    load_and_query()

