import numpy as np

from priorlens import EmbeddingRetriever, HybridRetriever, Patent, TfidfRetriever


def test_hybrid_retriever_combines_scores_and_explanations():
    patents = [
        Patent("A1", "Neural device", "An accelerator"),
        Patent("A2", "Solar panel", "Photovoltaic frame"),
    ]
    vectors = {
        "Neural device\nAn accelerator": [1.0, 0.0],
        "Solar panel\nPhotovoltaic frame": [0.0, 1.0],
        "neural solar": [0.7, 0.7],
    }
    semantic = EmbeddingRetriever(encoder=lambda texts: np.array([vectors[text] for text in texts]))
    hybrid = HybridRetriever([TfidfRetriever(), semantic]).fit(patents)

    results = hybrid.search("neural solar", top_k=2)

    assert {result.patent.publication_number for result in results} == {"A1", "A2"}
    assert results[0].score >= results[1].score
    assert "neural" in results[0].matched_terms or "solar" in results[0].matched_terms


def test_hybrid_retriever_rejects_invalid_weights():
    try:
        HybridRetriever([TfidfRetriever()], weights=[0.0])
    except ValueError as error:
        assert "positive" in str(error)
    else:
        raise AssertionError("Expected zero total weight to fail")
