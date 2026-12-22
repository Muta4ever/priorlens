#!/usr/bin/env python3
"""Compare lexical and optional semantic retrieval on one evaluation set."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from priorlens import (  # noqa: E402
    EmbeddingRetriever,
    HybridRetriever,
    TfidfRetriever,
    citation_queries,
    evaluate,
    load_patents_csv,
)


def evaluate_model(name, retriever, queries, top_k):
    summary = evaluate(
        lambda text, k: retriever.search(text, top_k=k),
        queries,
        ks=(top_k,),
    )
    print(
        f"{name}: Recall@{top_k}={summary.recall_at_k[top_k]:.4f} "
        f"NDCG@{top_k}={summary.ndcg_at_k[top_k]:.4f} "
        f"MRR={summary.mean_reciprocal_rank:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--corpus",
        type=Path,
        default=ROOT / "data/sample/patents_g06n3.csv",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--semantic",
        action="store_true",
        help="Also run all-MiniLM-L6-v2; downloads model weights if unavailable locally",
    )
    args = parser.parse_args()

    patents = load_patents_csv(args.corpus)
    queries = citation_queries(patents)
    print(f"Corpus: {len(patents)} patents; evaluation queries: {len(queries)}")

    lexical = TfidfRetriever().fit(patents)
    evaluate_model("TF-IDF", lexical, queries, args.top_k)

    if not args.semantic:
        print("Semantic model skipped. Re-run with --semantic after installing `.[semantic]`.")
        return

    semantic = EmbeddingRetriever().fit(patents)
    evaluate_model("MiniLM", semantic, queries, args.top_k)

    # Use fresh components here so the benchmark does not refit the same
    # MiniLM index a second time after the standalone semantic measurement.
    del semantic
    hybrid = HybridRetriever(
        [TfidfRetriever(), EmbeddingRetriever()],
        weights=[1.0, 1.0],
    ).fit(patents)
    evaluate_model("Hybrid", hybrid, queries, args.top_k)


if __name__ == "__main__":
    main()
