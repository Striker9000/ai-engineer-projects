"""Optional: one real question through project 01 against a local Ollama model.

Skipped unless you set AIP_LIVE=1 and Ollama is reachable. Slow on CPU (a minute or more).
"""
import json
import os
import urllib.request

import pytest


def ollama_up():
    try:
        with urllib.request.urlopen(os.getenv("OLLAMA_URL", "http://localhost:11434") + "/api/tags", timeout=2) as r:
            return bool(json.load(r).get("models"))
    except Exception:
        return False


@pytest.mark.skipif(os.getenv("AIP_LIVE") != "1" or not ollama_up(), reason="set AIP_LIVE=1 with Ollama running")
def test_live_rag_answer_cites_a_source(monkeypatch, tmp_path):
    import rag
    monkeypatch.setattr(rag, "INDEX", tmp_path / "index.json")
    out = rag.answer("How long do I have to get a refund on a general admission ticket?")
    assert out["sources"] and "[" in out["answer"]
