"""
PROJECT 04 - Research assistant (agent loop + citation checking)

Two phases, same as the video:

  PHASE 1  RESEARCH (agent loop)
      the model decides what to search, reads sources, searches again... then writes an answer
      with [S1]-style citations. It picks its own next step. That is what makes it an "agent".

  PHASE 2  CHECK THE CITATIONS ("but those citations must be checked")
      a. pull every claim + the exact quote that supports it (LLM, as JSON)
      b. does that quote REALLY appear in the cited source?   -> plain string match, no AI
      c. does the quote actually support the claim?            -> LLM as judge
      Anything that fails is flagged instead of shown as fact.

Run:
    python research.py "Who created RAG and what were its two parts?"
    python research.py --web "What is late chunking in RAG?"     # adds Brave web search (needs BRAVE_API_KEY)
"""
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.llm import chat_json, info, run_agent  # noqa: E402

HERE = Path(__file__).parent
SOURCES = {p.stem.split("_")[0]: p.read_text(encoding="utf-8") for p in sorted((HERE / "sources").glob("*.md"))}
BRAVE_KEY = os.getenv("BRAVE_API_KEY", "")   # only from the environment, never from a file in the repo
read_ids = []   # which sources the agent actually opened


# ------------------------------------------------------------ tools
def search_sources(query: str):
    words = set(re.findall(r"[a-z0-9]+", query.lower()))
    scored = []
    for sid, text in SOURCES.items():
        hits = sum(text.lower().count(w) for w in words if len(w) > 2)
        if hits:
            scored.append((hits, sid, text.splitlines()[0].lstrip("# ")))
    scored.sort(reverse=True)
    return [{"id": sid, "title": title} for _, sid, title in scored[:4]] or "no matches"


def read_source(source_id: str):
    sid = source_id.strip("[] ").upper()
    if sid not in SOURCES:
        return f"No source {sid}. Valid ids: {list(SOURCES)}"
    if sid not in read_ids:
        read_ids.append(sid)
    return SOURCES[sid]


def web_search(query: str):
    """Brave Search API. Results become sources W1, W2, ... so they can be cited and checked too."""
    key = BRAVE_KEY
    url = "https://api.search.brave.com/res/v1/web/search?count=5&q=" + urllib.parse.quote(query)
    req = urllib.request.Request(url, headers={"Accept": "application/json", "X-Subscription-Token": key})
    with urllib.request.urlopen(req, timeout=30) as r:
        results = json.load(r).get("web", {}).get("results", [])
    out = []
    for res in results:
        sid = f"W{sum(k.startswith('W') for k in SOURCES) + 1}"
        text = re.sub(r"<[^>]+>", "", f"# {res.get('title')}\n{res.get('url')}\n{res.get('description', '')}")
        SOURCES[sid] = text
        out.append({"id": sid, "title": res.get("title"), "url": res.get("url")})
    return out


TOOLS = {
    "search_sources": {"description": "Keyword search the source library. Returns source ids and titles.",
                       "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                                      "required": ["query"]}, "fn": search_sources},
    "read_source": {"description": "Read the full text of a source by id, e.g. S1.",
                    "parameters": {"type": "object", "properties": {"source_id": {"type": "string"}},
                                   "required": ["source_id"]}, "fn": read_source},
}
WEB_TOOL = {"web_search": {"description": "Search the web. Returns ids (W1...) you can then read_source.",
                           "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                                          "required": ["query"]}, "fn": web_search}}

SYSTEM = """You are a careful research assistant.
Search, then READ the relevant sources before answering. Do not answer from memory.
Write a short answer (3-6 sentences). Put the source id after each fact, like [S1].
If the sources don't cover something, say so."""


# ------------------------------------------------------------ citation checking
def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def check_citations(question, draft):
    used = {sid: SOURCES[sid] for sid in read_ids} or SOURCES
    ctx = "\n\n".join(f"<{sid}>\n{t}\n</{sid}>" for sid, t in used.items())
    claims = chat_json(
        f"Sources:\n{ctx}\n\nAnswer to check:\n{draft}\n\n"
        "List each factual claim in the answer. For each, give the source id it cites and an EXACT "
        "quote (copied word for word, max 30 words) from that source that supports it. "
        'Shape: {"claims": [{"claim": str, "source": str, "quote": str}]}',
        "You extract claims and supporting quotes. Copy quotes exactly.")["claims"]

    report = []
    for i, c in enumerate(claims, 1):
        sid = str(c.get("source", "")).strip("[] ").upper()
        quote = c.get("quote", "")
        if sid not in SOURCES:
            verdict = "FAIL: cites a source that does not exist"
        elif norm(quote) not in norm(SOURCES[sid]):
            verdict = "FAIL: quote not found in source (possible fabrication)"
        else:
            j = chat_json(f"Claim: {c.get('claim')}\nQuote from {sid}: {quote}\n\n"
                          'Does the quote fully support the claim? {"supported": true|false, "why": str}',
                          "You are a strict fact-checking judge.")
            verdict = "OK: supported" if j.get("supported") else f"FAIL: quote doesn't support it ({j.get('why')})"
        report.append((i, c.get("claim"), sid, verdict))
    return report


if __name__ == "__main__":
    args = sys.argv[1:]
    tools = dict(TOOLS)
    if "--web" in args:
        args.remove("--web")
        if BRAVE_KEY:
            tools.update(WEB_TOOL)
        else:
            print("(BRAVE_API_KEY not set, web search off)")
    question = " ".join(args) or "Who created RAG, when, and what two parts did the original system have?"
    print(f"Research assistant ({info()})\nQ: {question}\n\n--- phase 1: research ---")
    draft = run_agent(question, SYSTEM, tools, max_steps=8)
    print(f"\n--- draft answer ---\n{draft}\n\n--- phase 2: checking citations ---")
    report = check_citations(question, draft)
    for i, claim, sid, verdict in report:
        print(f"[{i}] {verdict}\n     {claim}  [{sid}]")
    bad = sum(1 for r in report if r[3].startswith("FAIL"))
    print(f"\n{len(report) - bad}/{len(report)} claims verified." + (" Treat flagged claims as unverified." if bad else ""))
