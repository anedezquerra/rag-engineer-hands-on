"""Chapter 7 - Mini-Project 7.4: Answer correctness & worst-case analysis.

Score end-to-end correctness against ground truth, then inspect the lowest
-scoring rows to see where the system fails.

Run:  python -m chapter7_evaluation.ex04_answer_correctness
"""
from ragas import evaluate
from ragas.metrics import answer_correctness

from chapter7_evaluation._shared import build_eval_dataset


def main() -> None:
    dataset = build_eval_dataset()
    result = evaluate(dataset, metrics=[answer_correctness])
    df = result.to_pandas().sort_values("answer_correctness")
    print(df.head())  # inspect the worst cases first


if __name__ == "__main__":
    main()
