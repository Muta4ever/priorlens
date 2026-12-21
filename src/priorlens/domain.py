"""Small, model-agnostic domain objects used throughout PriorLens."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Patent:
    """A patent record needed by the retrieval layer."""

    publication_number: str
    title: str
    abstract: str = ""

    @property
    def searchable_text(self) -> str:
        return f"{self.title}\n{self.abstract}".strip()


@dataclass(frozen=True, slots=True)
class SearchResult:
    """A ranked patent plus enough information to explain its score."""

    patent: Patent
    score: float
    matched_terms: tuple[str, ...] = ()
