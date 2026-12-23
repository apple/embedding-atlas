# Copyright (c) 2025 Apple Inc. Licensed under MIT License.

from fastapi import FastAPI
from fastapi.testclient import TestClient

from embedding_atlas.server import mount_bytes


def test_mount_bytes_sets_media_type_on_get_and_range():
    app = FastAPI()
    payload = b"0123456789abcdef"
    mount_bytes(app, "/data/test.parquet", "application/octet-stream", lambda: payload)
    client = TestClient(app)

    res = client.get("/data/test.parquet")
    assert res.status_code == 200
    assert res.content == payload
    assert res.headers["content-type"] == "application/octet-stream"

    head_res = client.head("/data/test.parquet")
    assert head_res.status_code == 200
    assert head_res.headers["content-type"] == "application/octet-stream"
    assert head_res.headers["content-length"] == str(len(payload))

    range_res = client.get("/data/test.parquet", headers={"Range": "bytes=0-3"})
    assert range_res.status_code == 206
    assert range_res.content == b"0123"
    assert range_res.headers["content-type"] == "application/octet-stream"
    assert range_res.headers["content-range"] == f"bytes 0-3/{len(payload)}"
