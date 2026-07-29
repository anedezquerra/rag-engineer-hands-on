"""Chapter 7 - Mini-Project 7.1: Evaluate a RAG system with ragas.

The four core metrics: context_precision, faithfulness, answer_relevancy,
context_recall.

Prereq:  pip install ragas datasets

Run:  python -m chapter7_evaluation.ex01_ragas_basics
"""
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)


def main() -> None:
    data = {
        "question": ["What is the capital of France?"],
        "answer": ["Paris is the capital of France."],
        "contexts": [["France is a country in Western Europe. Its capital is Paris."]],
        "ground_truth": ["Paris"],
    }
    dataset = Dataset.from_dict(data)

    result = evaluate(
        dataset,
        metrics=[context_precision, faithfulness, answer_relevancy, context_recall],
    )
    print(result)


if __name__ == "__main__":
    main()
