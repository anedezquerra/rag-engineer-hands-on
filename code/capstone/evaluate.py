"""Evaluation: run DocuMind over a labeled question set and report Ragas
metrics (faithfulness, answer relevance, context precision/recall).

This is the harness that should gate every design change in the capstone:
adopt a technique only when it lifts these numbers on your corpus.
"""
from __future__ import annotations

from typing import Dict, List

# (question, reference answer) pairs. Reference answers ground the
# context-recall / precision metrics. Tailor these to your own corpus.
LABELED_SET: List[Dict[str, str]] = [
    {"question": "What is the refund window?", "ground_truth": "30 days."},
    {
        "question": "How much parental leave do full-time employees get?",
        "ground_truth": "16 weeks.",
    },
    {
        "question": "What is the penalty for late expense submission?",
        "ground_truth": "A 10 percent penalty.",
    },
    {"question": "Who leads Project Alpha?", "ground_truth": "Maria Chen."},
    {"question": "How many sick days do interns get?", "ground_truth": "10 days."},
]


def build_eval_dataset():
    """Run the pipeline over the labeled set and collect the fields Ragas needs."""
    from datasets import Dataset

    from .pipeline import DocuMind
    from .retriever import build_retriever

    retriever = build_retriever()
    bot = DocuMind()

    rows = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
    for item in LABELED_SET:
        q = item["question"]
        contexts = [d.page_content for d in retriever.invoke(q)]
        answer = bot.ask(q)["answer"]
        bot.reset()  # evaluate each question independently
        rows["question"].append(q)
        rows["answer"].append(answer)
        rows["contexts"].append(contexts)
        rows["ground_truth"].append(item["ground_truth"])
    return Dataset.from_dict(rows)


def run() -> None:
    """Compute and print Ragas metrics for the labeled set."""
    from ragas import evaluate
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    dataset = build_eval_dataset()
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )
    print(result)


if __name__ == "__main__":
    run()
