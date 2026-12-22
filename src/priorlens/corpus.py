"""Explicit, dependency-light corpus ingestion."""

import csv
from collections.abc import Iterable
from pathlib import Path

from .domain import Patent
from .evaluation import EvaluationQuery


def load_patents_csv(path: str | Path) -> list[Patent]:
    """Load the stable PriorLens CSV contract.

    Required column: ``publication_number``.
    Optional columns: ``title`` and ``abstract``.
    """

    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "publication_number" not in reader.fieldnames:
            raise ValueError("CSV must contain a publication_number column")
        patents = [
            Patent(
                publication_number=(row.get("publication_number") or "").strip(),
                title=(row.get("title") or "").strip(),
                abstract=(row.get("abstract") or "").strip(),
                filing_date=(row.get("filing_date") or "").strip(),
                publication_date=(row.get("publication_date") or "").strip(),
                cpc_codes=_split_pipe_field(row.get("cpc_codes")),
                cited_patents=_split_pipe_field(row.get("cited_patents")),
            )
            for row in reader
        ]

    if any(not patent.publication_number for patent in patents):
        raise ValueError("Every patent must have a publication number")
    return patents


def _split_pipe_field(value: str | None) -> tuple[str, ...]:
    return tuple(part.strip() for part in (value or "").split("|") if part.strip())


def citation_queries(patents: Iterable[Patent]) -> list[EvaluationQuery]:
    """Build labels from citations whose targets are in the supplied corpus."""

    patents = tuple(patents)
    corpus_ids = {patent.publication_number for patent in patents}
    queries = []
    for patent in patents:
        relevant = frozenset(
            cited for cited in patent.cited_patents
            if cited in corpus_ids and cited != patent.publication_number
        )
        if relevant:
            queries.append(
                EvaluationQuery(
                    query_id=patent.publication_number,
                    text=patent.searchable_text,
                    relevant_publication_numbers=relevant,
                    exclude_publication_number=patent.publication_number,
                )
            )
    return queries
