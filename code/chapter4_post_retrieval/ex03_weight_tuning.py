"""Chapter 4 - Mini-Project 4.3: Tune the sparse/dense weight.

Sweep the BM25 vs. vector weight and measure hit_rate (from Chapter 2/common).

Run:  python -m chapter4_post_retrieval.ex03_weight_tuning
"""
from common import hit_rate, labeled_pairs
from chapter4_post_retrieval._shared import build_ensemble


def main() -> None:
    for w in [0.2, 0.4, 0.6, 0.8]:
        ens = build_ensemble(weights=(w, 1 - w))
        print(w, round(hit_rate(ens, labeled_pairs), 3))


if __name__ == "__main__":
    main()
