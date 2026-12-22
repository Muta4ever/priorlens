# Development corpus

`sample/patents_g06n3.csv` loads 3,000 valid patent records from a development
snapshot of US patents
classified under CPC prefix `G06N3`. It contains title, abstract, dates, CPC
codes, and pipe-delimited cited patent publication numbers.

The snapshot is used for local development and regression checks. It is not the
primary statistical benchmark: only citations whose target is also present in
the snapshot can be evaluated, so the usable citation-query count is much lower
than the patent count. A larger, documented benchmark corpus will be added after
the pipeline and evaluation design stabilize.

The data originated from the original PatentLens project and is being carried
forward with permission from the project contributor. PriorLens does not treat
the snapshot as a substitute for a broader benchmark or legal prior-art search.
