"""End-to-end automated tests for AI Research Assistant backend."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from starlette.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def test_document_parser_and_chunking(tmp_path: Path) -> None:
    from utils.document_parser import chunk_text, extract_text_from_file

    md_file = tmp_path / "paper.md"
    md_file.write_text(
        "# Multi-Agent RAG\nLangGraph orchestrates Research, Summarizer, Critic, and Editor agents.",
        encoding="utf-8",
    )
    text, ftype = extract_text_from_file(str(md_file))
    assert ftype == "MD"
    assert "LangGraph" in text

    html_file = tmp_path / "notes.html"
    html_file.write_text(
        "<html><body><script>bad()</script><h1>Title</h1><p>Hybrid vector retrieval uses L2 distance.</p></body></html>",
        encoding="utf-8",
    )
    html_text, html_type = extract_text_from_file(str(html_file))
    assert html_type == "HTML"
    assert "bad()" not in html_text
    assert "Hybrid vector retrieval" in html_text

    chunks = chunk_text("word " * 250, chunk_size=200, overlap=40)
    assert len(chunks) > 3


def test_end_to_end_upload_ask_agents_and_sessions(tmp_path: Path, monkeypatch) -> None:
    # Isolate DB and vector stores in temp directory and force offline mode
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("VECTOR_DB_PATH", str(tmp_path / "faiss_index"))
    monkeypatch.setenv("CONVERSATION_DB_PATH", str(tmp_path / "conversations.db"))

    import db.faiss_store as fs
    import db.multi_doc_store as mds
    import db.sqlite_memory as sm
    from main import app

    fs.VECTOR_DB_PATH = str(tmp_path / "faiss_index")
    fs.DOCUMENTS_PATH = fs.VECTOR_DB_PATH + "_documents.pkl"
    mds.multi_doc_store.base_path = str(tmp_path / "documents")
    os.makedirs(mds.multi_doc_store.base_path, exist_ok=True)
    sm.conversation_memory.db_path = str(tmp_path / "conversations.db")
    sm.conversation_memory._init_db()

    client = TestClient(app)

    assert client.get("/health").status_code == 200

    sample_doc = (
        b"Quantum batteries leverage quantum entanglement to accelerate charging speed. "
        b"Experimental prototypes demonstrated superextensive charging power scaling in microcavities."
    )

    # 1. Multi-doc upload (/upload-v2)
    up_v2 = client.post(
        "/upload-v2",
        files={"file": ("quantum_paper.txt", sample_doc, "text/plain")},
    )
    assert up_v2.status_code == 200
    assert up_v2.json()["chunks"] >= 1

    # 2. List documents
    docs_res = client.get("/documents")
    assert docs_res.status_code == 200
    assert any(d["original_filename"] == "quantum_paper.txt" for d in docs_res.json()["multi_docs"])

    # 3. Multi-agent multi-doc query (/ask-v2)
    ask_v2 = client.post(
        "/ask-v2",
        json={"query": "How do quantum batteries accelerate charging speed?", "top_k": 3},
    )
    assert ask_v2.status_code == 200
    body = ask_v2.json()
    assert "entanglement" in body["answer"].lower()
    assert len(body["workflow_log"]) >= 3
    session_id = body["session_id"]

    # 4. Session history & deletion
    hist = client.get(f"/sessions/{session_id}/history")
    assert hist.status_code == 200
    assert len(hist.json()["messages"]) == 2

    # 5. Legacy /upload + /ask-agents + /workflow/diagram + /stats
    up_v1 = client.post(
        "/upload",
        files={"file": ("legacy_note.txt", sample_doc, "text/plain")},
        data={"source": "legacy_note.txt"},
    )
    assert up_v1.status_code == 200

    ask_agents = client.post(
        "/ask-agents",
        json={"query": "What scaling did prototypes demonstrate?", "top_k": 3},
    )
    assert ask_agents.status_code == 200
    assert "scaling" in ask_agents.json()["answer"].lower()

    assert "research" in client.get("/workflow/diagram").json()["diagram"].lower()
    assert client.get("/stats").status_code == 200

    # 6. Delete document & session
    assert client.delete("/documents/quantum_paper_txt").status_code == 200
    assert client.delete(f"/sessions/{session_id}").status_code == 200
