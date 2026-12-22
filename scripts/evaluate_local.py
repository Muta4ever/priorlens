#!/usr/bin/env python3
"""Evaluate the lexical baseline on the committed development corpus."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from priorlens import TfidfRetriever, citation_queries, evaluate, load_patents_csv  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--corpus",
        type=Path,
        default=ROOT / "data/sample/patents_g06n3.csv",
        help="CSV corpus following the PriorLens schema",
    )
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    patents = load_patents_csv(args.corpus)
    queries = citation_queries(patents)
    retriever = TfidfRetriever().fit(patents)
    summary = evaluate(
        lambda text, top_k: retriever.search(text, top_k=top_k),
        queries,
        ks=(args.top_k,),
    )

    print(f"corpus_patents={len(patents)}")
    print(f"citation_queries={summary.query_count}")
    print(f"recall_at_{args.top_k}={summary.recall_at_k[args.top_k]:.4f}")
    print(f"ndcg_at_{args.top_k}={summary.ndcg_at_k[args.top_k]:.4f}")
    print(f"mrr={summary.mean_reciprocal_rank:.4f}")


if __name__ == "__main__":
    main()
