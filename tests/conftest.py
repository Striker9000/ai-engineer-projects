import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "01_document_assistant", ROOT / "01b_rag_website", ROOT / "02_voice_receptionist",
          ROOT / "03_invoice_processing", ROOT / "04_research_assistant", ROOT / "05_evaluation_platform"):
    sys.path.insert(0, str(p))

# Tests never call a real model unless you ask for it (see test_live.py).
os.environ.setdefault("LLM_BACKEND", "ollama")
# 01b signs session cookies with this in tests, so no .secret_key file gets written into the repo.
os.environ.setdefault("RAG_SECRET_KEY", "00" * 32)
