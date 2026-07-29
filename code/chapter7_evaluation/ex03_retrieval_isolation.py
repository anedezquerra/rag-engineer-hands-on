"""Chapter 7 - Mini-Project 7.3: Isolate retrieval quality.

context_precision + context_recall measure the retriever alone. If these are
low, fix chunking/embeddings/hybrid search - not the prompt.

Run:  python -m chapter7_evaluation.ex03_retrieval_isolation
"""
from ragas import evaluate
from ragas.metrics import context_precision, context_recall

from chapter7_evaluation._shared import build_eval_dataset


def main() -> None:
    dataset = build_eval_dataset()
    retrieval_result = evaluate(dataset, metrics=[context_precision, context_recall])
    print(retrieval_result)  # low here => fix retrieval, not generation


if __name__ == "__main__":
    main()
