from priorlens import Patent, TfidfRetriever


PATENTS = [
    Patent("A1", "Neural network accelerator", "A processor for machine learning inference."),
    Patent("A2", "Solar panel mounting", "A frame for photovoltaic modules."),
    Patent("A3", "Machine learning training", "A method for training a neural network."),
]


def test_search_ranks_relevant_patents_first():
    results = TfidfRetriever().fit(PATENTS).search("neural network", top_k=2)

    assert [result.patent.publication_number for result in results] == ["A1", "A3"]
    assert results[0].score > results[1].score


def test_search_is_deterministic_for_ties():
    patents = [Patent("B2", "Battery housing"), Patent("B1", "Battery housing")]

    results = TfidfRetriever().fit(patents).search("battery", top_k=2)

    assert [result.patent.publication_number for result in results] == ["B2", "B1"]


def test_empty_query_returns_no_results():
    retriever = TfidfRetriever().fit(PATENTS)

    assert retriever.search("   ") == []
