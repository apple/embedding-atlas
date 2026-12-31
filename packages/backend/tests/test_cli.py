# Copyright (c) 2025 Apple Inc. Licensed under MIT License.

from pathlib import Path

from embedding_atlas import cli


def test_determine_and_load_data_passes_expanded_home_path(tmp_path, monkeypatch):
    data_file = tmp_path / "sample.csv"
    data_file.write_text("x,y\n1,2\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    seen = []

    def fake_load(path: str):
        seen.append(path)
        return "loaded"

    monkeypatch.setattr(cli, "load_pandas_data", fake_load)

    result = cli.determine_and_load_data("~/sample.csv")
    assert result == "loaded"
    assert seen == [str(Path("~/sample.csv").expanduser())]
