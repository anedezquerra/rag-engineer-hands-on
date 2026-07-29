# Copilot Instructions

## Repository overview

This repository is a **modular LaTeX book** plus a runnable Python companion. It
is an academic, hands-on guide that teaches Retrieval-Augmented Generation (RAG)
in Python, progressing from a naive baseline to hierarchical chunking, query
routing, hybrid search + re-ranking, Graph RAG, agentic RAG (LangGraph),
evaluation (Ragas), and a portfolio capstone. The Python inside the book lives in
`lstlisting` blocks (illustrative); the `code/` folder holds the same examples as
executable scripts.

### File layout

- `main.tex` — master document. **Compile this file, not the chapters.** Holds
  `\documentclass`, `\input{preamble}`, title metadata, and the ordered matter:
  `frontmatter/cover` → `frontmatter/preface` → TOC → `\include{chapters/...}`
  (1–8) → `backmatter/conclusion` → bibliography (`\bibliography{references}`) →
  `backmatter/backcover`.
- `preamble.tex` — all packages, colors, `pystyle` listing style, shared TikZ
  styles (`stage`, `store`, `doc`, `note`, `arrow`, `biarrow`), pedagogical callout
  boxes (`objectives`, `keyterms`, `definitionbox`, `notebox`, `tipbox`, `pitfall`),
  and chapter title formatting. `\input` once from `main.tex`; no `\documentclass`.
- `references.bib` — BibTeX database of canonical RAG papers; cited via `\cite`
  in each chapter's `Further Reading` section and rendered by `\bibliography`.
- `frontmatter/cover.tex` — illustrated `titlepage` (front cover); reuses preamble
  colors plus local accents (`accent`, `primarydark`, `primarylight`).
- `frontmatter/preface.tex`, `backmatter/conclusion.tex` — unnumbered matter
  (`\chapter*`), pulled in with `\input`.
- `backmatter/backcover.tex` — back-cover blurb page (author bio + feature list).
- `chapters/chapterN-<slug>.tex` — numbered chapters 1–8 (`\chapter{...}`), each
  pulled in with `\include` so `\includeonly` can build a subset. Chapter 8 is the
  capstone. Each chapter carries TikZ diagrams, a Toolchain & Prerequisites
  section, Mini-Projects `N.1`–`N.6`, an Interview Q\&A section, a `Learning
  Objectives` box (top) and `Further Reading` + `Key Takeaways` sections (end).
- `chapters/appendix-production.tex` — lettered appendix (after `\appendix` in
  `main.tex`) consolidating cross-cutting Production, Security & Cost concerns
  (prompt injection, access control, PII, cost/latency, monitoring, governance).
- `chapters/appendix-math.tex` — lettered appendix: math refresher (vectors,
  cosine similarity, softmax, ranking/probability notation).
- `chapters/appendix-solutions.tex` — lettered appendix: worked solutions to the
  per-chapter `Exercises` sections (chapters 1–7 each end with `\section{Exercises}`).
- `backmatter/glossary.tex` — unnumbered `\chapter*` (in TOC) with a notation
  table and glossary of key RAG terms; `\input` in `\backmatter` before the bibliography.
- `code/` — runnable Python companion (not compiled by LaTeX). Per-chapter
  packages `chapterK_*/exNN_*.py`, shared `common/` (config + RAG helpers),
  `data/sample_handbook.md`, `requirements.txt`, and `.env`/`.env.example`. Run
  examples from `code/` with `python -m chapterK_*.exNN_*`.

## Build

There is no build script and no TeX distribution installed in this environment.
To produce the PDF, install a TeX distribution (TeX Live / MiKTeX) and compile.
A `.latexmkrc` is provided (pdflatex mode, `$bibtex_use=2`) so `latexmk` runs the
required `bibtex` + rerun passes automatically. See the root `README.md` for the
full build/prerequisite guide. The document uses `\tableofcontents`, `hyperref`,
`\bibliography`, `\makeindex`/`\printindex`, and `\frontmatter/\mainmatter`, so it
needs bibtex + makeindex passes and **at least twice** through pdflatex (latexmk
handles this):

```powershell
latexmk                 # preferred: uses .latexmkrc, resolves TOC/refs/bibtex/index
# or, without latexmk:
pdflatex main.tex
bibtex main
makeindex main
pdflatex main.tex
pdflatex main.tex
```

Clean auxiliary files with `latexmk -c`. There is no test or lint tooling.
To draft faster, uncomment `\includeonly{...}` in `main.tex` to build a subset of
chapters while keeping page/reference numbering.

## Document structure and conventions

- **Document class is `book`** with `\frontmatter` (Preface, TOC), `\mainmatter`
  (numbered chapters), and `\backmatter` (Conclusion), all switched in `main.tex`.
  Add numbered content as a new `chapters/` file included under `\mainmatter`; add
  unnumbered content (`\chapter*`) under front/back matter.
- **One chapter per file** under `chapters/`, named
  `chapterN-<kebab-slug>.tex`, wired into `main.tex` via `\include` in reading
  order. A new chapter means: create the file, then add its `\include` line.
- **Each chapter follows a fixed rhythm**: a theory `\section` (often with an
  `itemize` of named techniques in `\textbf{...}`), followed by a
  `\section{Mini-Project N: ...}` with a bold `\textbf{Objective:}` line and a
  Python `lstlisting`. Preserve this Objective → (Architecture) → Implementation
  pattern; mini-project numbers run sequentially with the chapters.
- **All code blocks use the shared `pystyle` listing style** defined in the
  preamble (`\lstset{style=pystyle}`, `language=Python`). Do not add per-listing
  style overrides or a second language style; extend `pystyle` in the preamble if
  new formatting is needed.
- **Colors are centralized** in the preamble (`primary`, `codegreen`, `codegray`,
  `codepurple`, `backcolour`). Reuse these named colors rather than inline RGB;
  `primary` drives chapter titles and hyperlinks.
- **Escape LaTeX specials in prose**: the source consistently writes `Q\&A`,
  `top-$K$`, and math like `$\rightarrow$`. Match this when editing text.
- **Code listings are pedagogical, not runnable end-to-end**: they assume shared
  objects (`llm`, `docs`, `retriever`, `vectorstore`, `rag_chain`) defined in
  earlier chapters, and some are explicitly `# simplified`. Do not "fix" a snippet
  by adding boilerplate that breaks the teaching flow; keep examples minimal and
  consistent with the LangChain / LangGraph / Ragas APIs already used.

## Editing guidance

- Chapter files are fragments: they contain no preamble or `\begin{document}` and
  must not be compiled directly — always build `main.tex`.
- When adding a chapter, create `chapters/chapterN-<slug>.tex`, add its `\include`
  to `main.tex`, keep the theory-then-mini-project structure, increment the
  mini-project number, and rely on the existing `preamble.tex` (styles, colors,
  packages) rather than introducing new packages unless required.
- Add shared packages/colors/styles once in `preamble.tex`, never per chapter.
