"""End-to-end checks of /affect through FastAPI. Loads the real MiniLM and checkpoint."""

import importlib
import os

import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    os.environ["EMBED_DEVICE"] = "cpu"
    os.environ["HEART_API_KEY"] = "test-key"
    service = importlib.import_module("embedding_service")
    if service.heart_engine is None:
        pytest.skip("heart checkpoint not available")
    return TestClient(service.app)


AUTH = {"Authorization": "Bearer test-key"}


def test_requires_key(client):
    assert client.post("/affect", json={"messages": ["hi"]}).status_code == 401
    assert client.post("/affect", json={"messages": ["hi"]}, headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_affect_ok(client):
    r = client.post("/affect", json={"messages": ["I have chest pain", "I am really scared"]}, headers=AUTH)
    assert r.status_code == 200
    body = r.json()
    assert body["care_plan"]["distress_level"] in {"low", "elevated", "high"}
    assert "do not present yourself as a doctor" in body["prompt_block"]


def test_rejects_oversized_and_empty(client):
    assert client.post("/affect", json={"messages": ["x" * 9000]}, headers=AUTH).status_code == 422
    assert client.post("/affect", json={"messages": []}, headers=AUTH).status_code == 422
    assert client.post("/affect", json={"messages": ["  "]}, headers=AUTH).status_code == 400


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "heart": True}
