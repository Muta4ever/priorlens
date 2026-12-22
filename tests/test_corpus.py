from priorlens.corpus import citation_queries, load_patents_csv


def test_load_patents_csv(tmp_path):
    path = tmp_path / "patents.csv"
    path.write_text(
        "publication_number,title,abstract,cpc_codes,cited_patents\n"
        "A1,Neural device,An accelerator,G06N3/1|G06N3/2,A2|OUTSIDE\n"
        "A2,Older device,An older accelerator,G06N3/1,A1\n",
        encoding="utf-8",
    )

    patents = load_patents_csv(path)

    assert patents[0].publication_number == "A1"
    assert patents[0].searchable_text == "Neural device\nAn accelerator"
    assert patents[0].cpc_codes == ("G06N3/1", "G06N3/2")
    assert patents[0].cited_patents == ("A2", "OUTSIDE")


def test_citation_queries_keep_only_in_corpus_targets(tmp_path):
    path = tmp_path / "patents.csv"
    path.write_text(
        "publication_number,title,abstract,cited_patents\n"
        "A1,Neural device,An accelerator,A2|OUTSIDE\n"
        "A2,Older device,An older accelerator,A1\n",
        encoding="utf-8",
    )

    queries = citation_queries(load_patents_csv(path))

    assert queries[0].query_id == "A1"
    assert queries[0].relevant_publication_numbers == frozenset({"A2"})
    assert queries[0].exclude_publication_number == "A1"
