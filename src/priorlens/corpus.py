"""Explicit, dependency-light corpus ingestion."""

import csv
from pathlib import Path

from .domain import Patent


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
            )
            for row in reader
        ]

    if any(not patent.publication_number for patent in patents):
        raise ValueError("Every patent must have a publication number")
    return patents
