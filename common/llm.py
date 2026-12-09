"""
llm.py - one small wrapper so all 5 projects talk to an LLM the same way.

Two backends:
  anthropic : used automatically when ANTHROPIC_API_KEY is set. Fast, best quality.
  ollama    : free and offline, runs models on this laptop (slow on CPU, but works).

Override with environment variables:
  LLM_BACKEND=anthropic | ollama
  LLM_MODEL=claude-sonnet-5-5 | qwen3:4b | qwen3:8b | ...

Three functions are all you need:
  chat(prompt, system)           -> str          plain text answer
  chat_json(prompt, system)      -> dict         the model's answer parsed as JSON
  run_agent(task, system, tools) -> str          the tool-calling loop (projects 2 and 4)
"""
import json
import os
import re
import urllib.request

BACKEND = os.getenv("LLM_BACKEND") or ("anthropic" if os.getenv("ANTHROPIC_API_KEY") else "ollama")
MODEL = os.getenv("LLM_MODEL") or ("claude-sonnet-5-5" if BACKEND == "anthropic" else "qwen3:8b")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))  # keep small: the default can try to grab 30+ GB

_client = None


def _anthropic():
    global _client
    if _client is None:
        import anthropic
        _client = anthropic.Anthropic()
    return _client


def _ollama_post(payload):
    payload.setdefault("stream", False)
    payload.setdefault("think", False)          # qwen3 "thinking" off: faster, cleaner output
    payload.setdefault("options", {"num_ctx": NUM_CTX, "temperature": 0})
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        data = json.load(r)
    if "error" in data:
        raise RuntimeError(f"Ollama error: {data['error']}")
    return data["message"]


def _clean(text):
    # Some local models wrap reasoning in <think> tags. Drop it.
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


# ---------------------------------------------------------------- plain chat
def chat(prompt, system="", max_tokens=1024):
    """One question in, one text answer out."""
    if BACKEND == "anthropic":
        resp = _anthropic().messages.create(
            model=MODEL, max_tokens=max_tokens, system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in resp.content if b.type == "text").strip()
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    return _clean(_ollama_post({"model": MODEL, "messages": msgs})["content"])


def chat_json(prompt, system="", max_tokens=2048):
    """Ask for JSON and parse it. Raises ValueError if the model returns junk."""
    system = (system + "\n\nReply with ONE valid JSON object and nothing else.").strip()
    if BACKEND == "anthropic":
        text = chat(prompt, system, max_tokens)
    else:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        text = _clean(_ollama_post({"model": MODEL, "messages": msgs, "format": "json"})["content"])
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError(f"No JSON in model reply: {text[:300]}")
    return json.loads(match.group(0))


# ---------------------------------------------------------------- tool calling
def run_agent(task, system, tools, max_steps=8, verbose=True, history=None):
    """
    The agent loop. This is the core idea behind projects 2 and 4:

        1. send the conversation + the list of tools to the model
        2. if the model asks to call a tool -> run the Python function, send the result back
        3. repeat until the model answers in plain text (or we hit max_steps)

    tools = {"tool_name": {"description": str, "parameters": <JSON schema>, "fn": callable}}
    history: pass the same list back in to keep a multi-turn conversation going.
    Returns the model's final text.
    """
    history = history if history is not None else []
    history.append({"role": "user", "content": task})

    for _ in range(max_steps):
        if BACKEND == "anthropic":
            resp = _anthropic().messages.create(
                model=MODEL, max_tokens=1500, system=system, messages=history,
                tools=[{"name": n, "description": t["description"], "input_schema": t["parameters"]}
                       for n, t in tools.items()],
            )
            history.append({"role": "assistant", "content": resp.content})
            calls = [(b.id, b.name, b.input) for b in resp.content if b.type == "tool_use"]
            text = "".join(b.text for b in resp.content if b.type == "text").strip()
        else:
            msgs = [{"role": "system", "content": system}] + history
            msg = _ollama_post({
                "model": MODEL, "messages": msgs,
                "tools": [{"type": "function", "function": {
                    "name": n, "description": t["description"], "parameters": t["parameters"]}}
                    for n, t in tools.items()],
            })
            history.append(msg)
            calls = [(c.get("id", ""), c["function"]["name"], c["function"]["arguments"])
                     for c in msg.get("tool_calls") or []]
            text = _clean(msg.get("content"))

        if not calls:               # no tool requested -> this is the final answer
            return text

        results = []
        for call_id, name, args in calls:
            if isinstance(args, str):
                args = json.loads(args or "{}")
            if verbose:
                print(f"   [tool] {name}({json.dumps(args)})")
            try:
                out = tools[name]["fn"](**args) if name in tools else f"Unknown tool {name}"
            except Exception as e:   # tool errors go back to the model so it can recover
                out = f"ERROR: {e}"
            out = out if isinstance(out, str) else json.dumps(out)
            if verbose:
                print(f"   [result] {out[:160]}")
            results.append((call_id, name, out))

        if BACKEND == "anthropic":
            history.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": cid, "content": out} for cid, _, out in results]})
        else:
            for _, name, out in results:
                history.append({"role": "tool", "tool_name": name, "content": out})

    return "(stopped: hit max_steps without a final answer)"


def info():
    return f"backend={BACKEND} model={MODEL}"
