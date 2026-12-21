from priorlens import Patent, SearchResult
from priorlens.evaluation import EvaluationQuery, evaluate


def test_evaluation_reports_recall_ndcg_and_mrr():
    results = [
        SearchResult(Patent("A2", "wrong"), 0.9),
        SearchResult(Patent("A1", "right"), 0.8),
    ]
    query = EvaluationQuery("q1", "query", frozenset({"A1"}))

    summary = evaluate(lambda _text, _k: results, [query], ks=(1, 2))

    assert summary.query_count == 1
    assert summary.recall_at_k == {1: 0.0, 2: 1.0}
    assert summary.ndcg_at_k == {1: 0.0, 2: 1 / 1.584962500721156}
    assert summary.mean_reciprocal_rank == 0.5
