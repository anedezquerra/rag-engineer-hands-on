"""Chapter 1 - Mini-Project 1.4: A fully local / offline RAG stack.

HuggingFace embeddings + Chroma + a local Ollama chat model, so nothing leaves
your machine and no API key is required.

Prereqs:
  pip install langchain-huggingface sentence-transformers chromadb langchain-ollama
  # and a running Ollama server with the model pulled:  ollama pull llama3.1

Run:  python -m chapter1_standard_baseline.ex04_local_stack
(or set LLM_PROVIDER=local in .env and reuse the other scripts)
"""
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common import build_rag_chain, load_sample_docs


def main() -> None:
    docs = load_sample_docs()
    splits = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200
    ).split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = Chroma.from_documents(
        splits, embeddings, persist_directory="chroma_db"
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    llm = ChatOllama(model="llama3.1")  # runs fully on your machine
    rag_chain = build_rag_chain(retriever, llm=llm)
    print(rag_chain.invoke({"input": "What are the key policies mentioned?"})["answer"])


if __name__ == "__main__":
    main()

