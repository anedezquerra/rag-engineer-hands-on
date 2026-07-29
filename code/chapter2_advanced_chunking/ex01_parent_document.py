"""Chapter 2 - Mini-Project 2.1: Parent-document retrieval.

Embed small child chunks for precise matching, but return the larger parent
chunk for richer context.

Run:  python -m chapter2_advanced_chunking.ex01_parent_document
"""
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common import get_embeddings, load_sample_docs


def main() -> None:
    docs = load_sample_docs()

    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=0)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)

    vectorstore = Chroma(
        collection_name="split_parents", embedding_function=get_embeddings()
    )
    store = InMemoryStore()

    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=store,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
    )
    retriever.add_documents(docs)

    retrieved = retriever.invoke("What is the penalty for late submission?")
    for d in retrieved:
        print(d.page_content[:200], "...\n")


if __name__ == "__main__":
    main()
