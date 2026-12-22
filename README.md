# PriorLens

PriorLens is an explainable prior-art search system for early patent research.
It is an independent rebuild inspired by the useful ideas in the original PatentLens
project, with a cleaner architecture and room to grow into semantic search,
citation-aware evaluation, and claim-level analysis.

## Current status

The first slice is intentionally small and testable:

- a typed patent document model;
- a retriever protocol that keeps search independent from any specific model;
- a deterministic TF-IDF baseline;
- an optional sentence-embedding retriever using the same search interface;
- a weighted hybrid retriever for combining lexical and semantic evidence;
- ranked results with scores and matched-term explanations.
- a stable CSV corpus contract;
- citation-aware Recall, NDCG, and MRR evaluation primitives.

Larger-scale patent-citation datasets and the user interface will be added on top
of this core. Install the semantic extra when you want to load the default
`all-MiniLM-L6-v2` model:

```bash
pip install -e '.[semantic]'
```

## Development

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest
```

Run the local citation-based evaluation:

```bash
python scripts/evaluate_local.py
```

Compare both retrievers on the same queries:

```bash
python scripts/compare_retrievers.py
pip install -e '.[semantic]'
python scripts/compare_retrievers.py --semantic
```

With `--semantic`, the comparison also reports the equal-weight hybrid model.

The committed 3,012-row G06N3 snapshot is a development corpus, not a final
benchmark. See [`data/README.md`](data/README.md) for its scope and limitations.

## Design direction

PriorLens separates the system into four layers:

1. **Domain** — patent records, search requests, and ranked results.
2. **Retrieval** — interchangeable lexical, semantic, and hybrid indexes.
3. **Evaluation** — citation-based relevance datasets and ranking metrics.
4. **Application** — API and UI flows that consume the core without owning model logic.

The system is a research aid, not legal advice or a novelty determination.
