# Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import pytest
from embedding_atlas.server import mount_bytes
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    app = FastAPI()
    mount_bytes(app, "/data", "application/octet-stream", lambda: b"abcdef")
    with TestClient(app) as client:
        yield client


@pytest.mark.parametrize(
    "value,expected,interval",
    [
        ("bytes=1-2", b"bc", "1-2"),
        ("bytes=2-", b"cdef", "2-5"),
        ("bytes=-3", b"def", "3-5"),
        ("bytes=-9", b"abcdef", "0-5"),
        ("bytes=3-900", b"def", "3-5"),
        ("Bytes=5-", b"f", "5-5"),
    ],
)
def test_get_byte_range(client, value, expected, interval):
    response = client.get("/data", headers={"Range": value})
    assert response.status_code == 206
    assert response.content == expected
    assert response.headers["Content-Range"] == f"bytes {interval}/6"
    assert int(response.headers["Content-Length"]) == len(expected)


@pytest.mark.parametrize("value", ["bytes=6-", "bytes=-0", "bytes=8-10"])
def test_unsatisfiable_byte_range(client, value):
    response = client.get("/data", headers={"Range": value})
    assert response.status_code == 416
    assert response.headers["Content-Range"] == "bytes */6"


@pytest.mark.parametrize(
    "value", ["bytes=-", "bytes=4-2", "bytes=0-1,4-5", "items=1-2"]
)
def test_ignored_range(client, value):
    response = client.get("/data", headers={"Range": value})
    assert response.status_code == 200
    assert response.content == b"abcdef"


def test_head_reports_full_length(client):
    response = client.head("/data", headers={"Range": "bytes=0-1"})
    assert response.status_code == 200
    assert response.headers["Content-Length"] == "6"
    assert response.content == b""
