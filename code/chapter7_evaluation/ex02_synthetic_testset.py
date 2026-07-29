"""Chapter 7 - Mini-Project 7.2: Generate a synthetic test set.

Let ragas mine your documents for question/answer/context triples so you don't
have to hand-write an evaluation set.

Prereq:  pip install ragas datasets

Run:  python -m chapter7_evaluation.ex02_synthetic_testset
Output:  eval_set.csv
"""
from ragas.testset import TestsetGenerator

from common import get_embeddings, get_llm, load_sample_docs


def main() -> None:
    docs = load_sample_docs()
    generator = TestsetGenerator.from_langchain(
        generator_llm=get_llm(), embeddings=get_embeddings()
    )
    testset = generator.generate_with_langchain_docs(docs, testset_size=10)
    testset.to_pandas().to_csv("eval_set.csv", index=False)
    print("Wrote eval_set.csv")


if __name__ == "__main__":
    main()
