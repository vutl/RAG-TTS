"""The stand-in RAG server must speak the contract that rag_stream_client parses."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from fastapi.testclient import TestClient

_spec = importlib.util.spec_from_file_location(
    "fake_rag_server", Path(__file__).resolve().parents[1] / "scripts" / "fake_rag_server.py"
)
fake = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fake)  # type: ignore[union-attr]


def test_stream_contract():
    fake.TOKEN_DELAY_S = 0
    client = TestClient(fake.app)
    resp = client.post("/chat", params={"stream": "true"}, json={"question": "xin chào?", "workspace_id": "default", "history": []})
    lines = [ln[5:].strip() for ln in resp.text.splitlines() if ln.startswith("data:")]
    assert lines[-1] == "[DONE]"
    answer = "".join(json.loads(ln)["delta"] for ln in lines[:-1])
    assert answer.startswith("Bạn vừa hỏi: xin chào.")


def test_non_stream_and_validation():
    client = TestClient(fake.app)
    ok = client.post("/chat", json={"question": "a", "workspace_id": "default"}).json()
    assert ok["answer"] and ok["source_documents"] == []
    assert client.post("/chat", json={"question": "a"}).status_code == 422
    assert client.get("/workspaces").json()[0]["workspace_id"] == "default"
