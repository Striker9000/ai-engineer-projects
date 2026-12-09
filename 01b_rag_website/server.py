"""
PROJECT 01b - The RAG as a website other people can use.

The request path (learn to draw this):
  browser -> (DNS / IP) -> network or Tailscale -> this server :8000 -> login check
          -> /ask -> permission filter -> retrieve -> LLM -> answer + sources -> audit log

Run (from this folder):
    python users.py seed-demo            # first time only: demo users
    python server.py                     # only THIS machine can reach it  (127.0.0.1)
    $env:HOST="0.0.0.0"; python server.py   # every machine on the network can (needs a firewall rule)

Then open http://localhost:8000 (or http://<server-ip>:8000 from another device).

Endpoints:
    GET  /          chat page (or login page if you're not signed in)
    POST /login     {"username","password"} -> sets a session cookie
    POST /logout
    POST /ask       {"question"} -> {"answer","sources"}     (must be logged in)
    GET  /health    "ok" (for monitoring)
"""
import base64
import hashlib
import hmac
import json
import os
import secrets
import sys
import time
from datetime import datetime
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "01_document_assistant"))
import rag  # noqa: E402
import users  # noqa: E402
from common.llm import info  # noqa: E402

# Point the Project 01 pipeline at THIS folder's docs (which include a managers-only doc).
rag.DOCS = HERE / "docs"
rag.INDEX = HERE / "index.json"

# permissions.json is yours to edit (git-ignored). The example ships with the repo.
_perm_file = HERE / "permissions.json"
if not _perm_file.exists():
    _perm_file = HERE / "permissions.example.json"
PERMS = json.loads(_perm_file.read_text(encoding="utf-8"))
AUDIT = HERE / "audit.jsonl"
# Session-signing key: RAG_SECRET_KEY (hex) from the environment if set, else a random one saved
# to .secret_key on first run (git-ignored, stays on this machine).
SECRET_FILE = HERE / ".secret_key"
if os.getenv("RAG_SECRET_KEY"):
    SECRET = bytes.fromhex(os.environ["RAG_SECRET_KEY"])
else:
    if not SECRET_FILE.exists():
        SECRET_FILE.write_text(secrets.token_hex(32))
    SECRET = bytes.fromhex(SECRET_FILE.read_text().strip())
SESSION_HOURS = 12

app = FastAPI(title="Starlight Lounge Ask")


# ------------------------------------------------------------ sessions (signed cookie)
def make_token(user, role):
    body = f"{user}|{role}|{int(time.time()) + SESSION_HOURS * 3600}"
    sig = hmac.new(SECRET, body.encode(), hashlib.sha256).hexdigest()
    return base64.urlsafe_b64encode(f"{body}|{sig}".encode()).decode()


def read_token(token):
    try:
        user, role, exp, sig = base64.urlsafe_b64decode(token.encode()).decode().split("|")
    except Exception:
        return None
    good = hmac.new(SECRET, f"{user}|{role}|{exp}".encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, good) or int(exp) < time.time():
        return None
    return {"user": user, "role": role}


def current_user(request: Request):
    return read_token(request.cookies.get("session", ""))


# ------------------------------------------------------------ permissions
def allowed_for(role):
    """Returns the filter rag.retrieve uses. Code decides access, never the model."""
    return lambda source: source not in PERMS or role in PERMS[source]


# ------------------------------------------------------------ routes
@app.get("/health")
def health():
    return {"status": "ok", "llm": info()}


@app.post("/login")
async def login(request: Request, response: Response):
    data = await request.json()
    role = users.check(data.get("username", ""), data.get("password", ""))
    if not role:
        time.sleep(1)                                   # slows down password guessing
        raise HTTPException(401, "Wrong username or password")
    response.set_cookie("session", make_token(data["username"], role),
                        httponly=True, samesite="lax", max_age=SESSION_HOURS * 3600)
    return {"user": data["username"], "role": role}


@app.post("/logout")
def logout(response: Response):
    response.delete_cookie("session")
    return {"ok": True}


@app.post("/ask")
async def ask(request: Request):
    who = current_user(request)
    if not who:
        raise HTTPException(401, "Please sign in")
    question = (await request.json()).get("question", "").strip()[:500]
    if not question:
        raise HTTPException(400, "Empty question")
    t0 = time.time()
    result = rag.answer(question, allowed=allowed_for(who["role"]))
    sources = [{"n": i, "source": h["source"], "section": h["section"]} for i, h in enumerate(result["sources"], 1)]
    with open(AUDIT, "a", encoding="utf-8") as f:     # who asked what, and what they were shown
        f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "user": who["user"],
                            "role": who["role"], "question": question,
                            "sources": [s["source"] for s in sources],
                            "seconds": round(time.time() - t0, 1)}) + "\n")
    return {"answer": result["answer"], "sources": sources}


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    who = current_user(request)
    return PAGE.replace("__USER__", json.dumps(who))


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Starlight Lounge - Ask</title>
<style>
 *{box-sizing:border-box} body{margin:0;font-family:system-ui,Segoe UI,sans-serif;background:#0f1220;color:#e8e8ef}
 header{padding:14px 18px;border-bottom:1px solid #262b40;display:flex;justify-content:space-between;align-items:center}
 header b{color:#f2c14e} main{max-width:760px;margin:0 auto;padding:18px}
 .card{background:#171b2e;border:1px solid #262b40;border-radius:10px;padding:16px;margin-bottom:12px}
 input,button{font:inherit;padding:10px 12px;border-radius:8px;border:1px solid #333a57;background:#0f1220;color:inherit}
 button{background:#f2c14e;color:#111;border:0;font-weight:600;cursor:pointer} button:disabled{opacity:.5}
 .row{display:flex;gap:8px} .row input{flex:1} .q{color:#9aa3c7;margin:0 0 6px} .src{font-size:13px;color:#9aa3c7;margin-top:8px}
 .err{color:#ff7a7a} small{color:#9aa3c7} a{color:#9aa3c7}
</style></head><body>
<header><div><b>Starlight Lounge</b> &middot; Ask the handbook</div><div id="who"></div></header>
<main>
 <div id="login" class="card" hidden>
  <p>Sign in to ask questions.</p>
  <div class="row"><input id="u" placeholder="username" autocomplete="username">
  <input id="p" type="password" placeholder="password" autocomplete="current-password"><button id="lb">Sign in</button></div>
  <p id="lerr" class="err"></p>
 </div>
 <div id="chat" hidden>
  <div class="row card"><input id="q" placeholder="e.g. Can I get a refund on my ticket?"><button id="ab">Ask</button></div>
  <div id="log"></div>
 </div>
</main>
<script>
const me = __USER__;
const $ = id => document.getElementById(id);
const esc = s => s.replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
if (me) { $('chat').hidden = false; $('who').innerHTML = esc(me.user) + ' (' + esc(me.role) + ') &middot; <a href="#" id="lo">sign out</a>';
          $('lo').onclick = async e => { e.preventDefault(); await fetch('/logout',{method:'POST'}); location.reload(); }; }
else    { $('login').hidden = false; }

$('lb').onclick = async () => {
  const r = await fetch('/login', {method:'POST', headers:{'Content-Type':'application/json'},
                                   body: JSON.stringify({username:$('u').value, password:$('p').value})});
  if (r.ok) location.reload(); else $('lerr').textContent = (await r.json()).detail;
};
$('p').onkeydown = e => { if (e.key === 'Enter') $('lb').click(); };

$('ab').onclick = async () => {
  const q = $('q').value.trim(); if (!q) return;
  const box = document.createElement('div'); box.className = 'card';
  box.innerHTML = '<p class="q">' + esc(q) + '</p><small>Thinking...</small>';
  $('log').prepend(box); $('ab').disabled = true; $('q').value = '';
  try {
    const r = await fetch('/ask', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({question:q})});
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail);
    box.innerHTML = '<p class="q">' + esc(q) + '</p><div>' + esc(d.answer) + '</div><div class="src">' +
      d.sources.map(s => '[' + s.n + '] ' + esc(s.source) + ' &rsaquo; ' + esc(s.section)).join('<br>') + '</div>';
  } catch (e) { box.innerHTML += '<p class="err">' + esc(e.message) + '</p>'; }
  $('ab').disabled = false; $('q').focus();
};
$('q').onkeydown = e => { if (e.key === 'Enter') $('ab').click(); };
</script></body></html>"""


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")      # 127.0.0.1 = this machine only. 0.0.0.0 = whole network.
    port = int(os.getenv("PORT", "8000"))
    rag.build_index()
    print(f"LLM: {info()}\nOpen http://{'localhost' if host == '127.0.0.1' else '<this-machine-ip>'}:{port}")
    uvicorn.run(app, host=host, port=port)
