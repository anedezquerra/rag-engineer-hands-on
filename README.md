# Mastering Retrieval-Augmented Generation (RAG) in Python

A comprehensive, hands-on academic guide to senior-level RAG development, by
**PhD Aned Esquerra Arguelles**. The book is written in modular LaTeX and ships
with a runnable Python companion in [`code/`](code/).

---

## What's Inside

The book progresses from a naive baseline to production-grade systems:

| Part | Content |
|------|---------|
| **Chapter 1** | The standard RAG baseline: indexing, retrieval, generation. |
| **Chapter 2** | Advanced chunking & document parsing. |
| **Chapter 3** | Pre-retrieval: query transformation & routing. |
| **Chapter 4** | Post-retrieval: re-ranking & hybrid search. |
| **Chapter 5** | Graph RAG: structured knowledge extraction. |
| **Chapter 6** | Agentic RAG: tool-calling & LangGraph. |
| **Chapter 7** | Evaluating RAG systems (Ragas, TruLens). |
| **Chapter 8** | Portfolio-ready capstone project (DocuMind). |
| **Appendix A** | Production, Security & Cost. |
| **Appendix B** | Mathematical refresher. |
| **Appendix C** | Solutions to exercises. |
| **Back matter** | Glossary & notation, bibliography. |

Every chapter opens with **Learning Objectives** and closes with **Further
Reading**, **Key Takeaways**, and **Exercises**, and carries pedagogical callout
boxes (notes, tips, pitfalls) plus TikZ diagrams.

---

## Repository Structure

```
.
├── main.tex                 # master document — compile THIS, not the chapters
├── preamble.tex             # shared packages, colors, TikZ + callout-box styles
├── references.bib           # bibliography database
├── .latexmkrc               # latexmk build configuration
├── frontmatter/             # cover + preface
├── chapters/                # chapters 1–8 and appendices A–C
├── backmatter/              # conclusion, glossary/notation, back cover
└── code/                    # runnable Python companion (see code/README.md)
```

---

## Building the Book

### Prerequisites

- A TeX distribution: **TeX Live** (Linux/macOS) or **MiKTeX** (Windows).
- `latexmk` (bundled with both distributions).
- The build uses `pdflatex` + `bibtex` + `makeindex`; all packages are standard CTAN packages.

### Build

From the repository root:

```bash
latexmk           # builds main.pdf (runs pdflatex + bibtex + makeindex as needed)
latexmk -c        # clean auxiliary files (keeps the PDF)
latexmk -C        # clean everything including the PDF
```

The output is `main.pdf`. To draft a subset of chapters, uncomment the
`\includeonly{...}` line in `main.tex`.

> **Note:** the bibliography requires a bibtex pass. `latexmk` runs it
> automatically; a first raw `pdflatex` run alone will show unresolved-citation
> warnings until bibtex and a second pass complete.

---

## Companion Code

The [`code/`](code/) folder contains a runnable implementation of every
mini-project, a shared `common/` package (provider switch for OpenAI or a fully
local stack), and the Chapter 8 **DocuMind** capstone in `code/capstone/`.

```bash
cd code
pip install -r requirements.txt
cp .env.example .env          # add your OPENAI_API_KEY (or set LLM_PROVIDER=local)
python -m capstone.app        # run the capstone chat CLI
```

See [`code/README.md`](code/README.md) for full details.

---

## Author

**PhD Aned Esquerra Arguelles** — PhD in Systems Engineering, with research and
practice spanning artificial intelligence, machine and deep learning, data
science, and robust optimization.
