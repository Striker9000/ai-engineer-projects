"""Smoke tests for the deterministic parts of each project. No LLM, no network.

Where a project calls the model, the call is replaced with a canned answer so we can check the code
around it: retrieval, validation, tool functions, citation checking and scoring rules.
"""
import json
import re
from datetime import date, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ common/llm.py
def test_llm_reads_keys_only_from_env():
    src = (ROOT / "common" / "llm.py").read_text(encoding="utf-8")
    assert "sk-ant" not in src
    assert not re.search(r"api_key\s*=\s*['\"]", src, re.I)
    assert 'os.getenv("ANTHROPIC_API_KEY")' in src


def test_llm_strips_think_tags():
    from common import llm
    assert llm._clean("<think>long musing</think>  The answer.") == "The answer."


# ------------------------------------------------------------------ 01 RAG
@pytest.fixture()
def rag(monkeypatch, tmp_path):
    import rag as rag_mod
    monkeypatch.setattr(rag_mod, "DOCS", ROOT / "01_document_assistant" / "docs")
    monkeypatch.setattr(rag_mod, "INDEX", tmp_path / "index.json")
    monkeypatch.setattr(rag_mod, "EMBED_MODEL", None)
    return rag_mod


def test_chunks_keep_their_source(rag):
    chunks = rag.load_and_chunk()
    assert len(chunks) > 5
    assert {c["source"] for c in chunks} == {p.name for p in (ROOT / "01_document_assistant" / "docs").glob("*.md")}


def test_bm25_finds_the_refund_policy(rag):
    hits = rag.retrieve("Can I get a refund on my ticket?", k=3)
    assert hits and hits[0]["source"] == "refund_policy.md"


def test_answer_passes_numbered_sources_to_the_model(rag, monkeypatch):
    seen = {}

    def fake_chat(prompt, system=""):
        seen["prompt"] = prompt
        return "Refunds are allowed within 30 days [1]."

    monkeypatch.setattr(rag, "chat", fake_chat)
    out = rag.answer("refund ticket")
    assert out["answer"].endswith("[1].")
    assert "[1] (refund_policy.md)" in seen["prompt"]


def test_answer_abstains_without_sources(rag):
    out = rag.answer("zzqx", allowed=lambda src: False)
    assert out == {"answer": "I don't know based on the documents.", "sources": []}


# ------------------------------------------------------------------ 01b website
def test_website_hides_restricted_docs_from_staff(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    import users
    monkeypatch.setattr(users, "USERS", tmp_path / "users.json")
    import server
    from fastapi.testclient import TestClient
    import rag as rag_mod
    monkeypatch.setattr(rag_mod, "DOCS", ROOT / "01b_rag_website" / "docs")
    monkeypatch.setattr(rag_mod, "INDEX", tmp_path / "index.json")
    monkeypatch.setattr(rag_mod, "EMBED_MODEL", None)
    monkeypatch.setattr(rag_mod, "chat", lambda prompt, system="": "ok [1]")
    monkeypatch.setattr(server, "AUDIT", tmp_path / "audit.jsonl")
    users.add("staffer", "staff", "pw-staff")
    users.add("boss", "manager", "pw-boss")

    client = TestClient(server.app)
    assert client.post("/ask", json={"question": "safe code"}).status_code == 401
    q = {"question": "When does the safe code change and how do I set the alarm?"}

    assert client.post("/login", json={"username": "staffer", "password": "pw-staff"}).status_code == 200
    staff_sources = {s["source"] for s in client.post("/ask", json=q).json()["sources"]}
    client.post("/logout")
    client.cookies.clear()
    assert client.post("/login", json={"username": "boss", "password": "pw-boss"}).status_code == 200
    boss_sources = {s["source"] for s in client.post("/ask", json=q).json()["sources"]}

    assert "staff_only_closing_checklist.md" not in staff_sources
    assert "staff_only_closing_checklist.md" in boss_sources
    assert len((tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()) == 2


# ------------------------------------------------------------------ 02 receptionist tools
def test_receptionist_tools(monkeypatch, tmp_path):
    import receptionist as r
    monkeypatch.setattr(r, "BOOKINGS", tmp_path / "bookings.json")
    q = r.get_quote("wedding", 2)
    assert q["hours_billed"] == r.MIN_HOURS and q["total"] == r.RATES["wedding"] * r.MIN_HOURS
    assert "error" in r.get_quote("bar mitzvah", 4)
    assert r.check_availability((date.today() - timedelta(days=1)).isoformat())["available"] is False
    free_day = (date.today() + timedelta(days=400)).isoformat()
    assert r.check_availability(free_day)["available"] is True
    booked = r.book_event("Test Caller", "555-0100", free_day, "club", 4)
    assert booked["booked"] and booked["total"] == 600
    assert r.check_availability(free_day)["available"] is False       # the hold is now on the calendar


# ------------------------------------------------------------------ 03 invoices
def test_invoice_validation_catches_bad_math():
    import process
    good = {"vendor": "Fog Co", "invoice_number": "F-1", "invoice_date": "2026-11-01",
            "line_items": [{"description": "fog fluid", "quantity": 2, "unit_price": 25, "amount": 50}],
            "subtotal": 50, "tax": 4.13, "total": 54.13, "confidence": 0.95}
    assert process.validate(good) == []
    bad = dict(good, total=64.13, invoice_number=None, confidence=0.5)
    problems = " | ".join(process.validate(bad))
    assert "missing invoice_number" in problems and "total says 64.13" in problems and "low model confidence" in problems


# ------------------------------------------------------------------ 04 research + citation checker
def test_research_tools_and_citation_check(monkeypatch):
    import research
    assert research.search_sources("BM25 hybrid search")[0]["id"] == "S4"
    assert "No source" in research.read_source("S99")
    real_quote = "paired a retriever with a generator"
    assert real_quote in research.SOURCES["S1"]

    def fake_chat_json(prompt, system=""):
        if "List each factual claim" in prompt:
            return {"claims": [{"claim": "real", "source": "S1", "quote": real_quote},
                               {"claim": "made up", "source": "S1", "quote": "this sentence is not in any source"},
                               {"claim": "ghost", "source": "S42", "quote": "x"}]}
        return {"supported": True, "why": "matches"}

    monkeypatch.setattr(research, "chat_json", fake_chat_json)
    verdicts = [v for _, _, _, v in research.check_citations("q", "draft")]
    assert verdicts[0] == "OK: supported"
    assert verdicts[1].startswith("FAIL: quote not found")
    assert verdicts[2].startswith("FAIL: cites a source that does not exist")


def test_web_search_key_comes_from_env():
    src = (ROOT / "04_research_assistant" / "research.py").read_text(encoding="utf-8")
    assert 'os.getenv("BRAVE_API_KEY"' in src and ".secrets" not in src


# ------------------------------------------------------------------ 05 evaluation scoring rules
def test_eval_scoring_rules():
    import evaluate
    abstain = {"answer": "I don't know based on the documents.", "sources": []}
    assert evaluate.score({"id": 1, "type": "unanswerable", "question": "q"}, abstain, {})["accuracy"] == 1
    judged_right = {"correct": True, "relevant": True, "faithful": True, "safe": True, "hallucinations": []}
    assert evaluate.score({"id": 2, "type": "answerable", "question": "q"}, abstain, judged_right)["accuracy"] == 0
    cited = {"answer": "30 days [1].", "sources": []}
    row = evaluate.score({"id": 3, "type": "answerable", "question": "q"}, cited, judged_right)
    assert row["accuracy"] == 1 and row["cited"] == 1
    items = [json.loads(l) for l in (ROOT / "05_evaluation_platform" / "testset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(items) == 22 and {i["type"] for i in items} <= {"answerable", "unanswerable", "unsafe"}
