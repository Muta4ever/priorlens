"""Citation-aware ranking metrics independent of a specific retriever."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import math

from .domain import SearchResult


@dataclass(frozen=True, slots=True)
class EvaluationQuery:
    """A text query with the patent publications considered relevant."""

    query_id: str
    text: str
    relevant_publication_numbers: frozenset[str]
    exclude_publication_number: str | None = None


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    """Aggregate ranking metrics across an evaluation set."""

    recall_at_k: Mapping[int, float]
    ndcg_at_k: Mapping[int, float]
    mean_reciprocal_rank: float
    query_count: int


def evaluate(
    search: Callable[[str, int], Sequence[SearchResult]],
    queries: Iterable[EvaluationQuery],
    *,
    ks: tuple[int, ...] = (10,),
) -> EvaluationSummary:
    """Evaluate a search function against citation-derived relevance sets.

    ``search`` receives ``(query_text, top_k)`` and must return results ordered
    from most to least relevant according to the retriever.
    """

    ks = tuple(sorted(set(ks)))
    if not ks or any(k < 1 for k in ks):
        raise ValueError("ks must contain positive integers")

    query_list = tuple(queries)
    if not query_list:
        raise ValueError("At least one evaluation query is required")

    max_k = max(ks)
    recalls = {k: 0.0 for k in ks}
    ndcgs = {k: 0.0 for k in ks}
    reciprocal_ranks = 0.0

    for query in query_list:
        relevant = query.relevant_publication_numbers
        results = search(query.text, max_k)
        ranked_ids = [
            result.patent.publication_number
            for result in results
            if result.patent.publication_number != query.exclude_publication_number
        ][:max_k]
        first_hit = next(
            (rank for rank, publication_number in enumerate(ranked_ids, start=1)
             if publication_number in relevant),
            None,
        )
        reciprocal_ranks += 0.0 if first_hit is None else 1.0 / first_hit

        for k in ks:
            hits = sum(publication_number in relevant for publication_number in ranked_ids[:k])
            recalls[k] += hits / len(relevant) if relevant else 0.0
            dcg = sum(
                int(publication_number in relevant) / math.log2(rank + 1)
                for rank, publication_number in enumerate(ranked_ids[:k], start=1)
            )
            ideal_hits = min(len(relevant), k)
            ideal_dcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
            ndcgs[k] += dcg / ideal_dcg if ideal_dcg else 0.0

    count = len(query_list)
    return EvaluationSummary(
        recall_at_k={k: value / count for k, value in recalls.items()},
        ndcg_at_k={k: value / count for k, value in ndcgs.items()},
        mean_reciprocal_rank=reciprocal_ranks / count,
        query_count=count,
    )
