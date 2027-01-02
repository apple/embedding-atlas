# Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import io
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from embedding_atlas.data_source import DataSource
from embedding_atlas.server import make_server
from fastapi.testclient import TestClient


def export(tmp_path, df, format, predicate=None):
    data_source = DataSource("test-selection-export", df, {})
    app = make_server(data_source, static_path=str(tmp_path), duckdb_uri="server")
    query = {"predicate": predicate, "format": format}
    return TestClient(app).post("/data/selection", json=query)


def parse(content: bytes, format: str) -> list[dict]:
    if format == "json":
        return json.loads(content)
    if format == "jsonl":
        return [json.loads(line) for line in content.splitlines()]
    if format == "csv":
        return pd.read_csv(io.BytesIO(content)).to_dict("records")
    return pq.read_table(io.BytesIO(content)).to_pylist()


@pytest.mark.parametrize("format", ["json", "jsonl", "csv", "parquet"])
def test_export_selected_rows(tmp_path, format):
    df = pd.DataFrame({"id": [1, 2, 3], "text": ["a", 'b, "c"', "d\ne"]})
    response = export(tmp_path, df, format, predicate="id > 1")
    assert response.status_code == 200
    assert parse(response.content, format) == [
        {"id": 2, "text": 'b, "c"'},
        {"id": 3, "text": "d\ne"},
    ]


@pytest.mark.parametrize("format", ["json", "jsonl", "csv", "parquet"])
def test_export_keeps_small_numbers(tmp_path, format):
    df = pd.DataFrame({"p": [1e-12, 0.1234567890123456]})
    response = export(tmp_path, df, format)
    assert [row["p"] for row in parse(response.content, format)] == df["p"].to_list()


def test_export_csv_keeps_long_vectors(tmp_path):
    vector = np.arange(1536, dtype=np.float32)
    response = export(tmp_path, pd.DataFrame({"vector": [vector]}), "csv")
    [row] = parse(response.content, "csv")
    assert json.loads(row["vector"]) == vector.tolist()


@pytest.mark.parametrize("format", ["json", "jsonl"])
def test_export_json_with_binary_data(tmp_path, format):
    df = pd.DataFrame({"id": [1], "image": [{"bytes": b"\x89PNG\xff"}]})
    response = export(tmp_path, df, format)
    assert response.status_code == 200
    assert parse(response.content, format)[0]["id"] == 1


def test_export_errors(tmp_path):
    df = pd.DataFrame({"text": ["a"]})
    assert export(tmp_path, df, "xlsx").status_code == 500
    # Fails while the rows are read.
    response = export(tmp_path, df, "json", predicate="text::INT > 0")
    assert response.status_code == 500
    assert "Could not convert" in response.json()["error"]
