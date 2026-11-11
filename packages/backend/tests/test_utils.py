# Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import io

import pandas as pd
import pyarrow.parquet as pq
import pytest
from embedding_atlas.utils import load_pandas_data, to_parquet_bytes


@pytest.mark.parametrize("suffix", [".jsonl", ".ndjson"])
def test_load_pandas_data_newline_delimited_json(tmp_path, suffix):
    path = tmp_path / f"data{suffix}"
    path.write_text('{"a": 1, "b": "x"}\n{"a": 2, "b": "y"}\n')

    df = load_pandas_data(str(path))

    assert df["a"].tolist() == [1, 2]
    assert df["b"].tolist() == ["x", "y"]


@pytest.mark.parametrize(
    "url,reader",
    [
        ("https://example.com/data.parquet?download=true", "read_parquet"),
        ("https://example.com/data.jsonl?X-Amz-Signature=abc", "read_json"),
    ],
)
def test_load_pandas_data_url_with_query_string(monkeypatch, url, reader):
    calls = []
    for name in ["read_csv", "read_json", "read_parquet"]:
        monkeypatch.setattr(
            pd, name, lambda *args, name=name, **kwargs: calls.append((name, args[0]))
        )

    load_pandas_data(url)

    assert calls == [(reader, url)]


@pytest.mark.parametrize(
    "filename,lines",
    [("data.jsonl.gz", True), ("data.ndjson.bz2", True), ("data.json.gz", False)],
)
def test_load_pandas_data_compressed_json(tmp_path, filename, lines):
    path = tmp_path / filename
    expected = pd.DataFrame({"a": [1, 2], "b": ["x, y", "z"]})
    expected.to_json(path, orient="records", lines=lines)

    df = load_pandas_data(str(path))

    assert df.equals(expected)


def test_to_parquet_bytes_drops_unnamed_pandas_index():
    df = pd.concat([pd.DataFrame({"a": [1, 2]}), pd.DataFrame({"a": [3]})])

    table = pq.read_table(io.BytesIO(to_parquet_bytes(df)))

    assert table.column_names == ["a"]
    assert table.column("a").to_pylist() == [1, 2, 3]


def test_to_parquet_bytes_keeps_named_pandas_index():
    df = pd.DataFrame({"id": ["x", "y"], "a": [1, 2]}).set_index("id")

    table = pq.read_table(io.BytesIO(to_parquet_bytes(df)))

    assert sorted(table.column_names) == ["a", "id"]
