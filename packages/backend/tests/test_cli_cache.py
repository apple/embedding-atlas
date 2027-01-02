# Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import pandas as pd
import pytest
from click.testing import CliRunner
from embedding_atlas.cli import main
from fastapi.testclient import TestClient


@pytest.fixture
def launch(tmp_path, monkeypatch):
    """Run the command line tool, and return a client of the server it starts."""
    monkeypatch.setattr(
        "embedding_atlas.cache.user_cache_path", lambda name: tmp_path / "cache"
    )
    apps = []
    monkeypatch.setattr(
        "embedding_atlas.cli.uvicorn.run", lambda app, **_: apps.append(app)
    )
    (tmp_path / "static").mkdir()

    def run(*args):
        args = [*args, "--static", str(tmp_path / "static")]
        CliRunner().invoke(main, args, catch_exceptions=False)
        return TestClient(apps[-1])

    return run


def write_data(path, **columns):
    data = {"x": [0.0, 1.0, 2.0], "y": [0.0, 1.0, 2.0], "text": ["a", "b", "c"]}
    pd.DataFrame(data | columns).to_parquet(path)
    return [str(path), "--x", "x", "--y", "y", "--text", "text"]


def test_cache_is_kept_for_the_same_data(launch, tmp_path):
    args = write_data(tmp_path / "data.parquet")
    launch(*args).post("/data/cache/labels", json=["label"])
    assert launch(*args).get("/data/cache/labels").json() == ["label"]


@pytest.mark.parametrize(
    "columns",
    [
        {"x": [2.0, 1.0, 0.0]},
        {"text": ["c", "b", "a"]},
        {"text": ["a", "b", None]},
    ],
)
def test_cache_is_not_reused_when_the_file_changes(launch, tmp_path, columns):
    launch(*write_data(tmp_path / "data.parquet")).post("/data/cache/labels", json=[])
    client = launch(*write_data(tmp_path / "data.parquet", **columns))
    assert client.get("/data/cache/labels").status_code == 404


@pytest.mark.parametrize(
    "options", [["--sample", "2"], ["--query", "SELECT * FROM data WHERE x > 0"]]
)
def test_cache_is_not_reused_for_other_rows(launch, tmp_path, options):
    args = write_data(tmp_path / "data.parquet")
    launch(*args).post("/data/cache/labels", json=[])
    client = launch(*args, *options)
    assert client.get("/data/cache/labels").status_code == 404


@pytest.mark.parametrize(
    "before, after",
    [
        ([0, 1, 2], [0, 1, 3]),
        ([1, 1, 2, 2], [3, 3, 4, 4]),
    ],
)
def test_cache_is_not_reused_when_an_additional_table_changes(
    launch, tmp_path, before, after
):
    extra = tmp_path / "extra.parquet"
    args = write_data(tmp_path / "data.parquet") + ["--table", "extra", str(extra)]
    pd.DataFrame({"value": before}).to_parquet(extra)
    launch(*args).post("/data/cache/labels", json=[])
    pd.DataFrame({"value": after}).to_parquet(extra)
    assert launch(*args).get("/data/cache/labels").status_code == 404
