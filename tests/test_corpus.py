from priorlens.corpus import load_patents_csv


def test_load_patents_csv(tmp_path):
    path = tmp_path / "patents.csv"
    path.write_text(
        "publication_number,title,abstract\nA1,Neural device,An accelerator\n",
        encoding="utf-8",
    )

    patents = load_patents_csv(path)

    assert patents[0].publication_number == "A1"
    assert patents[0].searchable_text == "Neural device\nAn accelerator"
