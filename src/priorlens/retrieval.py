"""Interchangeable retrieval implementations."""

from collections.abc import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .domain import Patent, SearchResult


class TfidfRetriever:
    """A transparent lexical baseline for patent similarity search.

    The implementation deliberately exposes a small interface that semantic and
    hybrid retrievers can implement later: fit once, then search many times.
    """

    name = "tfidf"

    def __init__(self) -> None:
        self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self._patents: tuple[Patent, ...] = ()
        self._matrix = None

    def fit(self, patents: Sequence[Patent]) -> "TfidfRetriever":
        if not patents:
            raise ValueError("At least one patent is required to fit the retriever")
        self._patents = tuple(patents)
        self._matrix = self._vectorizer.fit_transform(p.searchable_text for p in self._patents)
        return self

    def search(self, query: str, *, top_k: int = 10) -> list[SearchResult]:
        if self._matrix is None:
            raise RuntimeError("The retriever must be fitted before searching")
        if not query.strip():
            return []
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        query_vector = self._vectorizer.transform([query])
        scores = (self._matrix @ query_vector.T).toarray().ravel()
        ranked = sorted(range(len(scores)), key=lambda index: (-scores[index], index))

        query_terms = set(query.lower().split())
        results = []
        for index in ranked[:top_k]:
            patent = self._patents[index]
            matched = tuple(
                term for term in self._vectorizer.get_feature_names_out()
                if term in query_terms and self._vectorizer.vocabulary_.get(term) is not None
            )
            results.append(SearchResult(patent=patent, score=float(scores[index]), matched_terms=matched))
        return results


class EmbeddingRetriever:
    """Dense semantic retrieval using a sentence-embedding encoder.

    By default, the encoder is loaded lazily from ``sentence-transformers``. A
    compatible callable can be injected for tests or for a custom embedding
    service. It must accept a sequence of strings and return a 2D array-like
    object of embeddings.
    """

    name = "embedding"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", encoder=None) -> None:
        self.model_name = model_name
        self._encoder = encoder
        self._patents: tuple[Patent, ...] = ()
        self._matrix: np.ndarray | None = None

    def _get_encoder(self):
        if self._encoder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "EmbeddingRetriever requires the semantic extra. "
                    "Install with `pip install -e '.[semantic]'`."
                ) from exc
            self._encoder = SentenceTransformer(self.model_name)
        return self._encoder

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        encoder = self._get_encoder()
        if hasattr(encoder, "encode"):
            embeddings = encoder.encode(texts, normalize_embeddings=True)
        else:
            embeddings = encoder(texts)
        matrix = np.asarray(embeddings, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != len(texts):
            raise ValueError("The embedding encoder must return one vector per text")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.maximum(norms, 1e-12)

    def fit(self, patents: Sequence[Patent]) -> "EmbeddingRetriever":
        if not patents:
            raise ValueError("At least one patent is required to fit the retriever")
        self._patents = tuple(patents)
        self._matrix = self._encode([patent.searchable_text for patent in self._patents])
        return self

    def search(self, query: str, *, top_k: int = 10) -> list[SearchResult]:
        if self._matrix is None:
            raise RuntimeError("The retriever must be fitted before searching")
        if not query.strip():
            return []
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        query_vector = self._encode([query])[0]
        scores = self._matrix @ query_vector
        ranked = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
        return [
            SearchResult(patent=self._patents[index], score=float(scores[index]))
            for index in ranked[:top_k]
        ]


class HybridRetriever:
    """Weighted score fusion for complementary retrievers.

    Each component returns cosine-like scores in the same [0, 1] range for the
    current implementations. The component weights are normalized so callers
    can use intuitive values such as ``[2, 1]``.
    """

    name = "hybrid"

    def __init__(self, retrievers: Sequence, weights: Sequence[float] | None = None) -> None:
        if not retrievers:
            raise ValueError("At least one retriever is required")
        if weights is None:
            weights = [1.0] * len(retrievers)
        if len(retrievers) != len(weights) or any(weight < 0 for weight in weights):
            raise ValueError("weights must match retrievers and be non-negative")
        if not any(weights):
            raise ValueError("At least one weight must be positive")
        total = sum(weights)
        self._retrievers = tuple(retrievers)
        self._weights = tuple(weight / total for weight in weights)
        self._patents: tuple[Patent, ...] = ()

    def fit(self, patents: Sequence[Patent]) -> "HybridRetriever":
        if not patents:
            raise ValueError("At least one patent is required to fit the retriever")
        self._patents = tuple(patents)
        for retriever in self._retrievers:
            retriever.fit(self._patents)
        return self

    def search(self, query: str, *, top_k: int = 10) -> list[SearchResult]:
        if not self._patents:
            raise RuntimeError("The retriever must be fitted before searching")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        candidate_k = min(len(self._patents), max(top_k * 5, top_k))
        combined: dict[str, float] = {}
        patents_by_id: dict[str, Patent] = {}
        explanations: dict[str, set[str]] = {}
        for retriever, weight in zip(self._retrievers, self._weights):
            for result in retriever.search(query, top_k=candidate_k):
                publication_number = result.patent.publication_number
                combined[publication_number] = combined.get(publication_number, 0.0) + weight * result.score
                patents_by_id[publication_number] = result.patent
                explanations.setdefault(publication_number, set()).update(result.matched_terms)

        ranked_ids = sorted(combined, key=lambda publication_number: (-combined[publication_number], publication_number))
        return [
            SearchResult(
                patent=patents_by_id[publication_number],
                score=combined[publication_number],
                matched_terms=tuple(sorted(explanations[publication_number])),
            )
            for publication_number in ranked_ids[:top_k]
        ]
