"""Chapter 2 - Mini-Project 2.4: Token-based chunking.

Size chunks by model tokens (tiktoken) instead of characters, so you never
overflow the context window.

Run:  python -m chapter2_advanced_chunking.ex04_token_chunking
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common import load_sample_docs


def main() -> None:
    docs = load_sample_docs()
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base", chunk_size=256, chunk_overlap=32
    )
    token_chunks = splitter.split_documents(docs)
    print(f"Produced {len(token_chunks)} token-sized chunks")


if __name__ == "__main__":
    main()
