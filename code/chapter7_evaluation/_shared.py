"""Shared helpers for Chapter 7 (evaluation)."""
from datasets import Dataset

from common import build_rag_chain, build_vectorstore

# question -> ground-truth answer for the sample handbook.
GOLDEN = {
    "What is the refund window?": "30 days",
    "How much parental leave do full-time employees get?": "16 weeks",
    "What is the penalty for late expense submission?": "a 10 percent reduction",
    "How many paid sick days do employees get?": "10 days",
}


def build_eval_dataset() -> Dataset:
    """Run the RAG pipeline over the golden questions to build a ragas dataset."""
    retriever = build_vectorstore().as_retriever(search_kwargs={"k": 3})
    rag_chain = build_rag_chain(retriever)

    rows = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
    for question, truth in GOLDEN.items():
        res = rag_chain.invoke({"input": question})
        rows["question"].append(question)
        rows["answer"].append(res["answer"])
        rows["contexts"].append([d.page_content for d in res["context"]])
        rows["ground_truth"].append(truth)
    return Dataset.from_dict(rows)
