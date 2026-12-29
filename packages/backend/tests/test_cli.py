# Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import pytest
from embedding_atlas import cli


@pytest.mark.parametrize("name", ["org/name", "teknium/OpenHermes-2.5"])
def test_determine_and_load_data_hub_name(monkeypatch, name):
    monkeypatch.setattr(cli, "load_huggingface_data", lambda filename, splits: filename)

    assert cli.determine_and_load_data(name) == name


@pytest.mark.parametrize("name", ["missing.parquet", "data/missing.CSV", "a/b/c"])
def test_determine_and_load_data_missing_file(monkeypatch, name):
    monkeypatch.setattr(cli, "load_huggingface_data", lambda filename, splits: filename)

    with pytest.raises(FileNotFoundError):
        cli.determine_and_load_data(name)
