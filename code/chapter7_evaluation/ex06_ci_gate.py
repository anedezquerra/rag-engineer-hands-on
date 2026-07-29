"""Chapter 7 - Mini-Project 7.6: A CI regression gate.

Fail the build (non-zero exit) when quality drops below a threshold, so a bad
change can't silently ship. Wire this into your CI job.

Run:  python -m chapter7_evaluation.ex06_ci_gate
"""
import sys

from ragas import evaluate
from ragas.metrics import answer_relevancy, faithfulness

from chapter7_evaluation._shared import build_eval_dataset


def main() -> None:
    dataset = build_eval_dataset()
    result = evaluate(dataset, metrics=[faithfulness, answer_relevancy])

    faith = result["faithfulness"]
    if faith < 0.85:
        print(f"Quality gate failed: faithfulness={faith:.2f}")
        sys.exit(1)  # non-zero exit fails the CI job
    print(f"Quality gate passed: faithfulness={faith:.2f}")


if __name__ == "__main__":
    main()
