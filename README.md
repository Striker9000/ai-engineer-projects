# ai-engineer-projects (work in progress)

**This is in progress.** These are starter builds for five projects I'm working through to get good at
the stuff companies actually hire AI engineers for: RAG with citations, tool calling, structured
extraction, agents that check their own sources, and evaluation. Each one runs on its own with fake sample
data. None of them is finished, and I haven't measured accuracy on any of them yet, so there are no
results claimed here. When I have numbers, they'll go in this README with the command that produced them.

More of my work: https://tmaiconsultant.lovable.app/boards

## The projects

```
common/llm.py               one small wrapper: chat(), chat_json(), run_agent() (the tool-calling loop)
01_document_assistant/      RAG over docs/, answers with [n] citations           python rag.py
01b_rag_website/            the same RAG as a website with logins and per-role document access
02_voice_receptionist/      tool-calling booking agent for a fake DJ company      python receptionist.py --speak
03_invoice_processing/      LLM extracts, plain code checks the math, a human reviews the rest   python process.py
04_research_assistant/      agent loop + a citation checker that flags made-up quotes   python research.py
05_evaluation_platform/     scores project 01 on 22 test questions               python evaluate.py --limit 5
```

All the businesses, rates, invoices and documents are made up (a fictional lounge called Starlight Lounge
and a fictional DJ company called Nightshift DJ Services).

## Status

| Project | What runs today | What's next |
|---|---|---|
| 01 Document assistant | Chunks the docs by section, BM25 keyword search (pure Python), answers only from the retrieved chunks with `[n]` citations, says "I don't know" when nothing matches. Optional embeddings through Ollama (`EMBED_MODEL=nomic-embed-text`). | Run project 05 on BM25 vs embeddings and keep whichever scores better. |
| 01b RAG website | FastAPI site with login (salted PBKDF2 hashes), signed session cookies, a permission filter that removes restricted docs before retrieval so the model never sees them, and an audit log of who asked what. I've had it running on my home network. | HTTPS behind a reverse proxy, then real SSO instead of the local user list. |
| 02 Voice receptionist | The agent calls real Python functions to check the calendar, quote a price, place a booking hold or hand off to a human. Typed input, optional spoken replies with the Windows voice. | Speech to text with Whisper, then a real phone number. |
| 03 Invoice processing | Model pulls the fields out as JSON, code checks line items, subtotal + tax = total and required fields, and anything off goes to a review queue with the reason. Five sample invoices, including one where the total doesn't add up. | PDF invoices, then a bigger test set to see how often the extraction is right. |
| 04 Research assistant | Agent searches and reads a small source library and writes an answer with `[S1]` citations. Then every claim's quote gets string-matched against the source it cites, and an LLM judge checks the quote actually supports the claim. Optional Brave web search. | Measure how often citations pass on a fixed question set. |
| 05 Evaluation platform | 22 test questions (answerable, unanswerable, unsafe). Scores accuracy, relevance, faithfulness, hallucinations, safety and citations, and appends every run to `history.csv` so you can change one thing and compare. | Run the full baseline and publish the numbers. |

"What runs today" means what's built and wired up end to end on the sample data. The tests in `tests/`
check the parts that don't need a model. How well the model side does is exactly what I haven't measured yet.

## Setup

Python 3.10+.

**Free and offline (default):** install [Ollama](https://ollama.com) and `ollama pull qwen3:8b`. Expect 20 to
60 seconds per answer on a CPU-only laptop. The first call also loads the model.

**Faster:** set an Anthropic API key in your environment and every project switches to Claude
automatically. The key is only ever read from the environment, never from a file in this repo.

```powershell
setx ANTHROPIC_API_KEY "<your key>"     # then open a new terminal
```

Force a backend with `LLM_BACKEND=ollama` or `LLM_BACKEND=anthropic`, and a model with `LLM_MODEL=...`.
Web search in project 04 needs `BRAVE_API_KEY` in your environment (optional).

```bash
pip install -r requirements.txt
python -m pytest -q
```

The tests replace the model with canned answers, so they run in a few seconds without Ollama. Set
`AIP_LIVE=1` to also run one real question through project 01 against your local model.

### Running the website (01b)

```bash
cd 01b_rag_website
python users.py seed-demo      # 3 demo users with random passwords, written to demo_passwords.txt (git-ignored)
python server.py               # http://localhost:8000, this machine only
```

`docs/staff_only_closing_checklist.md` is restricted to managers in `permissions.example.json`. Log in as
the staff user and ask about the safe or the alarm, then as the manager, and compare the sources. Copy the
example to `permissions.json` to change who sees what.

## Troubleshooting

- `Ollama error ... out-of-memory ... kv cache`: the context is too big. Keep `OLLAMA_NUM_CTX` at 8192 (the default here).
- Takes minutes: the first call loads the model. Later calls are faster, or use the Anthropic backend.
- `No JSON in model reply`: small local models sometimes ramble. Re-run, or use a bigger model.
- Changed the docs in project 01 and the answers didn't change: `python rag.py --build`.

## License

MIT, see [LICENSE](LICENSE).
