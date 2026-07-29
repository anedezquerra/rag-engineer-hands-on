"""Chapter 2 - Mini-Project 2.5: Metadata filtering at retrieval time.

Attach metadata to chunks, then restrict retrieval to a subset (e.g. one
department) with a metadata filter.

Run:  python -m chapter2_advanced_chunking.ex05_metadata_filter
"""
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common import get_embeddings, load_sample_docs


def main() -> None:
    docs = load_sample_docs()
    splits = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50
    ).split_documents(docs)

    # Tag each chunk with a department so we can filter on it.
    for s in splits:
        text = s.page_content.lower()
        s.metadata["department"] = "HR" if any(
            k in text for k in ("vacation", "sick", "parental", "leave")
        ) else "Finance"

    vectorstore = FAISS.from_documents(splits, get_embeddings())
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 4, "filter": {"department": "HR"}}
    )
    hits = retriever.invoke("What is the parental leave policy?")
    for d in hits:
        print(d.metadata.get("department"), "->", d.page_content[:80].replace("\n", " "))


if __name__ == "__main__":
    main()
