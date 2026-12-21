"""Interchangeable retrieval implementations."""

from collections.abc import Sequence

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
