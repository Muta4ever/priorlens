import numpy as np

from priorlens import EmbeddingRetriever, Patent


def test_embedding_retriever_ranks_by_cosine_similarity():
    vectors = {
        "Neural device\nAn accelerator": [1.0, 0.0],
        "Solar panel\nPhotovoltaic frame": [0.0, 1.0],
        "Machine learning\nA neural method": [0.8, 0.2],
        "neural invention": [1.0, 0.0],
    }

    retriever = EmbeddingRetriever(encoder=lambda texts: np.array([vectors[text] for text in texts]))
    patents = [
        Patent("A1", "Neural device", "An accelerator"),
        Patent("A2", "Solar panel", "Photovoltaic frame"),
        Patent("A3", "Machine learning", "A neural method"),
    ]

    results = retriever.fit(patents).search("neural invention", top_k=3)

    assert [result.patent.publication_number for result in results] == ["A1", "A3", "A2"]
    assert results[0].score == 1.0


def test_embedding_retriever_requires_optional_dependency():
    retriever = EmbeddingRetriever()
    assert retriever.model_name == "all-MiniLM-L6-v2"
