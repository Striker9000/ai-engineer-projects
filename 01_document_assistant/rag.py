"""
PROJECT 01 - Document assistant (RAG: Retrieval-Augmented Generation)

The pipeline from the video, one function per box:

    documents -> process (chunk) -> embed/index -> store (index.json = our "vector database")
    question  -> retrieve top chunks -> LLM answers ONLY from those chunks, with [n] citations

Run:
    python rag.py --build                       # (re)build the index from ./docs
    python rag.py "Can I get a refund?"         # ask one question
    python rag.py                               # chat mode

Retrieval mode:
    default        BM25 keyword search (pure Python, no downloads). Great baseline.
    EMBED_MODEL=nomic-embed-text python rag.py --build
                   real embeddings via Ollama (run `ollama pull nomic-embed-text` first).
"""
import json
import math
import os
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.llm import chat, info  # noqa: E402

HERE = Path(__file__).parent
DOCS = HERE / "docs"
INDEX = HERE / "index.json"
EMBED_MODEL = os.getenv("EMBED_MODEL")  # unset = BM25 keyword retrieval
MAX_CHUNK_CHARS = 900


# ------------------------------------------------------------ 1. document processing
def load_and_chunk():
    """Split every doc into chunks. Here: one chunk per '## section', split again if too long.
    Each chunk keeps its source file + section name so we can cite it later."""
    chunks = []
    for path in sorted(DOCS.glob("*.*")):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("# ").strip()
        for section in re.split(r"\n(?=## )", text):
            heading = section.splitlines()[0].lstrip("# ").strip()
            body = section.strip()
            # long sections get cut on paragraph boundaries
            parts, buf = [], ""
            for para in body.split("\n\n"):
                if len(buf) + len(para) > MAX_CHUNK_CHARS and buf:
                    parts.append(buf)
                    buf = ""
                buf += para + "\n\n"
            parts.append(buf)
            for p in parts:
                if len(p.strip()) > 40:
                    chunks.append({"source": path.name, "section": heading,
                                   "text": f"{title} > {heading}\n{p.strip()}"})
    return chunks


# ------------------------------------------------------------ 2. embeddings / keyword index
STOPWORDS = set("""a an the and or but if of to in on at for by with from as is are was were be been
can could do does did i me my you your we our it its this that these those what which who how when where
get got have has had will would should may might not no yes there here than then so just about any""".split())


def stem(w):
    # crude stemmer: "refunds", "refunded", "refundable" -> "refund". Real projects use a library.
    for suf in ("able", "ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def tokenize(text):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def embed(texts):
    req = urllib.request.Request(
        "http://localhost:11434/api/embed",
        data=json.dumps({"model": EMBED_MODEL, "input": texts}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["embeddings"]


def build_index():
    chunks = load_and_chunk()
    if EMBED_MODEL:
        vectors = embed([c["text"] for c in chunks])
        for c, v in zip(chunks, vectors):
            c["vector"] = v
    INDEX.write_text(json.dumps({"embed_model": EMBED_MODEL, "chunks": chunks}), encoding="utf-8")
    print(f"Indexed {len(chunks)} chunks from {DOCS} ({'embeddings: ' + EMBED_MODEL if EMBED_MODEL else 'BM25 keywords'})")
    return chunks


def load_index():
    if not INDEX.exists():
        return build_index()
    data = json.loads(INDEX.read_text(encoding="utf-8"))
    if data.get("embed_model") != EMBED_MODEL:   # retrieval mode changed -> rebuild
        return build_index()
    return data["chunks"]


# ------------------------------------------------------------ 3. retrieval
def bm25_scores(query, chunks, k1=1.5, b=0.75):
    """BM25: the classic search-engine score. Rare words that appear in a chunk count a lot."""
    docs = [tokenize(c["text"]) for c in chunks]
    avg = sum(map(len, docs)) / len(docs)
    df = Counter(w for d in docs for w in set(d))
    n = len(docs)
    scores = []
    for d in docs:
        tf = Counter(d)
        s = 0.0
        for w in set(tokenize(query)):
            if w not in tf:
                continue
            idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / avg))
        scores.append(s)
    return scores


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) + 1e-9)


def retrieve(query, k=4, allowed=None):
    """allowed: optional function(source_filename) -> bool. Blocked chunks are removed BEFORE
    scoring, so the LLM never sees them. (Used by 01b for per-user permissions.)"""
    chunks = load_index()
    if allowed:
        chunks = [c for c in chunks if allowed(c["source"])]
        if not chunks:
            return []
    if EMBED_MODEL:
        qv = embed([query])[0]
        scores = [cosine(qv, c["vector"]) for c in chunks]
    else:
        scores = bm25_scores(query, chunks)
    ranked = sorted(zip(scores, chunks), key=lambda x: -x[0])
    return [dict(c, score=round(s, 3)) for s, c in ranked[:k] if s > 0]


# ------------------------------------------------------------ 4. generation with citations
SYSTEM = """You are the Starlight Lounge guest assistant.
Answer ONLY using the numbered sources you are given.
Cite every fact with its source number in square brackets, like [1] or [2].
If the sources do not contain the answer, say exactly: "I don't know based on the documents."
Never make up prices, times, or policies. Keep answers short (1-4 sentences)."""


def answer(question, k=4, allowed=None):
    hits = retrieve(question, k, allowed)
    if not hits:
        return {"answer": "I don't know based on the documents.", "sources": []}
    context = "\n\n".join(f"[{i}] ({h['source']})\n{h['text']}" for i, h in enumerate(hits, 1))
    prompt = f"Sources:\n{context}\n\nQuestion: {question}"
    return {"answer": chat(prompt, SYSTEM), "sources": hits}


def show(result):
    print("\n" + result["answer"] + "\n")
    for i, h in enumerate(result["sources"], 1):
        print(f"  [{i}] {h['source']} > {h['section']}  (score {h['score']})")
    print()


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--build"]:
        build_index()
    elif args:
        print(f"({info()})")
        show(answer(" ".join(args)))
    else:
        print(f"Starlight Lounge doc assistant ({info()}). Empty line to quit.")
        while (q := input("you> ").strip()):
            show(answer(q))
