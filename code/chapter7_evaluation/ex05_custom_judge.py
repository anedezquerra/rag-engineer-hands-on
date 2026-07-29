"""Chapter 7 - Mini-Project 7.5: A custom LLM-as-judge metric.

Sometimes you need a domain rule ragas doesn't ship - e.g. "does the answer cite
a policy number?". Write your own judge.

Run:  python -m chapter7_evaluation.ex05_custom_judge
"""
from chapter7_evaluation._shared import build_eval_dataset
from common import get_llm

llm = get_llm()


def cites_policy(sample) -> float:
    verdict = (
        llm.invoke(
            f"Does this answer cite a policy number? Reply yes/no.\n{sample['answer']}"
        )
        .content.strip()
        .lower()
    )
    return 1.0 if verdict.startswith("yes") else 0.0


def main() -> None:
    dataset = build_eval_dataset()
    scores = [cites_policy(row) for row in dataset]
    print("policy-citation rate:", sum(scores) / len(scores))


if __name__ == "__main__":
    main()
