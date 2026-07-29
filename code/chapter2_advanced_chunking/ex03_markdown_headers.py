"""Chapter 2 - Mini-Project 2.3: Markdown-header-aware splitting.

Each chunk keeps its heading path as metadata for citation and filtering.

Run:  python -m chapter2_advanced_chunking.ex03_markdown_headers
"""
from langchain_text_splitters import MarkdownHeaderTextSplitter

from common import DATA_DIR


def main() -> None:
    markdown_document = (DATA_DIR / "sample_handbook.md").read_text(encoding="utf-8")

    headers = [("#", "h1"), ("##", "h2"), ("###", "h3")]
    md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers)
    chunks = md_splitter.split_text(markdown_document)

    for c in chunks[:5]:
        print(c.metadata, "->", c.page_content[:80].replace("\n", " "))


if __name__ == "__main__":
    main()
