"""ASGI API Backend for AI Research Assistant (Starlette + Pydantic + Multi-Agent Orchestrator)."""

from __future__ import annotations

import os
import tempfile
from datetime import datetime

import numpy as np
import config  # noqa: F401  (loads .env configuration)
from agents.orchestrator import Orchestrator
from db.faiss_store import get_documents, load_faiss_index, save_faiss_index
from db.multi_doc_store import multi_doc_store
from db.sqlite_memory import conversation_memory
from db.vector_backend import create_flat_l2_index
from models.schemas import AskRequest
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from utils.document_parser import SUPPORTED_EXTENSIONS, chunk_text, extract_text_from_file
from utils.embeddings import get_embedding
from utils.llm_client import call_llm, generate_offline_summary
from utils.logger import api_logger

orchestrator = Orchestrator()


async def health(_request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "service": "ai-research-assistant"})


async def list_documents(_request: Request) -> JSONResponse:
    legacy_docs = get_documents()
    multi_docs = multi_doc_store.list_documents()
    all_docs = list(
        dict.fromkeys(legacy_docs + [doc.get("original_filename", doc["doc_id"]) for doc in multi_docs])
    )
    return JSONResponse(
        {
            "documents": all_docs,
            "multi_docs": multi_docs,
            "count": len(all_docs),
        }
    )


async def delete_document(request: Request) -> JSONResponse:
    doc_id = request.path_params["doc_id"]
    deleted = multi_doc_store.delete_document(doc_id)
    if not deleted:
        return JSONResponse({"detail": f"Document not found: {doc_id}"}, status_code=404)
    return JSONResponse({"status": "deleted", "doc_id": doc_id})


async def upload_file(request: Request) -> JSONResponse:
    form = await request.form()
    file = form.get("file")
    source = str(form.get("source") or (getattr(file, "filename", None) or "document"))
    if file is None or not hasattr(file, "read"):
        return JSONResponse({"detail": "No file provided"}, status_code=400)

    filename = getattr(file, "filename", None) or "document"
    _, ext = os.path.splitext(filename)
    ext = ext.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return JSONResponse(
            {"detail": f"Unsupported file format: {ext}. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"},
            status_code=400,
        )

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    temp_file.write(await file.read())
    temp_file.close()

    try:
        text, file_type = extract_text_from_file(temp_file.name)
        chunks = chunk_text(text)
        if not chunks:
            return JSONResponse({"detail": "No text could be extracted from the file"}, status_code=400)

        vectors = [get_embedding(c) for c in chunks]
        dim = len(vectors[0])

        index, metadata, documents = load_faiss_index()
        if index is None:
            index = create_flat_l2_index(dim)
            metadata = []
            documents = []

        if source not in documents:
            documents.append(source)

        index.add(np.array(vectors).astype("float32"))
        metadata.extend([{"chunk": c, "source": source, "file_type": file_type} for c in chunks])
        save_faiss_index(index, metadata, documents)

        return JSONResponse(
            {
                "status": "uploaded",
                "chunks": len(chunks),
                "source": source,
                "file_type": file_type,
                "characters": len(text),
            }
        )
    except ValueError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)
    except Exception as exc:
        api_logger.error(f"Upload error: {exc}", exc_info=True)
        return JSONResponse({"detail": f"Error processing file: {exc}"}, status_code=500)
    finally:
        if os.path.exists(temp_file.name):
            os.unlink(temp_file.name)


async def upload_file_v2(request: Request) -> JSONResponse:
    form = await request.form()
    file = form.get("file")
    if file is None or not hasattr(file, "read"):
        return JSONResponse({"detail": "No file provided"}, status_code=400)

    filename = getattr(file, "filename", None) or "document"
    _, ext = os.path.splitext(filename)
    ext = ext.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return JSONResponse(
            {"detail": f"Unsupported format: {ext}. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"},
            status_code=400,
        )

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    temp_file.write(await file.read())
    temp_file.close()

    try:
        text, file_type = extract_text_from_file(temp_file.name)
        chunks = chunk_text(text)
        if not chunks:
            return JSONResponse({"detail": "No text extracted"}, status_code=400)

        vectors = [get_embedding(c) for c in chunks]
        dim = len(vectors[0])

        index = create_flat_l2_index(dim)
        index.add(np.array(vectors).astype("float32"))
        metadata = [{"chunk": c, "source": filename, "file_type": file_type} for c in chunks]
        doc_info = {
            "original_filename": filename,
            "file_type": file_type,
            "upload_date": datetime.now().isoformat(),
            "characters": len(text),
            "chunks": len(chunks),
            "vectors": index.ntotal,
        }
        multi_doc_store.save_document_index(doc_id=filename, index=index, metadata=metadata, doc_info=doc_info)

        return JSONResponse(
            {
                "status": "uploaded",
                "filename": filename,
                "file_type": file_type,
                "chunks": len(chunks),
                "characters": len(text),
                "vectors": index.ntotal,
                "storage_type": "multi-doc",
            }
        )
    except ValueError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)
    except Exception as exc:
        api_logger.error(f"Upload-v2 error: {exc}", exc_info=True)
        return JSONResponse({"detail": f"Error: {exc}"}, status_code=500)
    finally:
        if os.path.exists(temp_file.name):
            os.unlink(temp_file.name)


async def ask(request: Request) -> JSONResponse:
    try:
        req = AskRequest.model_validate(await request.json())
    except Exception as exc:
        return JSONResponse({"detail": f"Invalid request body: {exc}"}, status_code=422)

    index, metadata, _ = load_faiss_index()
    if index is None:
        return JSONResponse({"detail": "No documents available"}, status_code=400)

    q_vec = np.array([get_embedding(req.query)]).astype("float32")
    search_k = req.top_k * 10 if req.source else req.top_k
    _, indices = index.search(q_vec, search_k)

    retrieved: list[str] = []
    sources: list[str] = []
    for i in indices[0]:
        if i < len(metadata):
            chunk_data = metadata[i]
            if req.source is None or chunk_data["source"] == req.source:
                retrieved.append(chunk_data["chunk"])
                sources.append(chunk_data["source"])
                if len(retrieved) >= req.top_k:
                    break

    if not retrieved:
        return JSONResponse({"detail": f"No content found for document: {req.source}"}, status_code=404)

    context = "\n\n".join(retrieved)
    prompt = f"Answer using context below:\n{context}\n\nQuestion: {req.query}"
    try:
        answer, _ = call_llm(prompt=prompt, temperature=0.2)
    except Exception:
        answer = generate_offline_summary(req.query, retrieved)

    return JSONResponse({"answer": answer, "sources": sources[: req.top_k]})


async def ask_multi_doc(request: Request) -> JSONResponse:
    try:
        req = AskRequest.model_validate(await request.json())
    except Exception as exc:
        return JSONResponse({"detail": f"Invalid request body: {exc}"}, status_code=422)

    session_id = req.session_id
    if not session_id:
        session_id = conversation_memory.create_session()
    elif not conversation_memory.session_exists(session_id):
        conversation_memory.create_session(session_id)

    conversation_memory.add_message(session_id, "user", req.query)
    context_history = conversation_memory.get_context(session_id, max_messages=10)

    result = orchestrator.process_query_multi_doc(
        query=req.query,
        doc_ids=req.doc_ids,
        top_k=req.top_k,
        conversation_context=context_history,
    )
    if result["status"] == "error":
        return JSONResponse({"detail": result["answer"]}, status_code=400)

    conversation_memory.add_message(
        session_id,
        "assistant",
        result["answer"],
        metadata={
            "sources": result.get("sources", []),
            "workflow_log": result.get("workflow_log", []),
            "searched_docs": result.get("searched_docs", []),
        },
    )
    return JSONResponse(
        {
            "answer": result["answer"],
            "sources": result.get("sources", []),
            "workflow_log": result.get("workflow_log", []),
            "metadata": result.get("metadata", {}),
            "searched_docs": result.get("searched_docs", []),
            "session_id": session_id,
        }
    )


async def ask_with_agents(request: Request) -> JSONResponse:
    try:
        req = AskRequest.model_validate(await request.json())
    except Exception as exc:
        return JSONResponse({"detail": f"Invalid request body: {exc}"}, status_code=422)

    session_id = req.session_id
    if not session_id:
        session_id = conversation_memory.create_session()
    elif not conversation_memory.session_exists(session_id):
        conversation_memory.create_session(session_id)

    conversation_memory.add_message(session_id, "user", req.query)
    context_history = conversation_memory.get_context(session_id, max_messages=10)

    result = orchestrator.process_query(
        query=req.query,
        top_k=req.top_k,
        source=req.source,
        conversation_context=context_history,
    )
    if result["status"] == "error":
        return JSONResponse({"detail": result["answer"]}, status_code=400)

    conversation_memory.add_message(
        session_id,
        "assistant",
        result["answer"],
        metadata={
            "sources": result.get("sources", []),
            "workflow_log": result.get("workflow_log", []),
        },
    )
    return JSONResponse(
        {
            "answer": result["answer"],
            "sources": result.get("sources", []),
            "workflow_log": result.get("workflow_log", []),
            "metadata": result.get("metadata", {}),
            "session_id": session_id,
        }
    )


async def create_session(_request: Request) -> JSONResponse:
    session_id = conversation_memory.create_session()
    metadata = conversation_memory.get_session_metadata(session_id) or {}
    return JSONResponse({"session_id": session_id, "created_at": metadata.get("created_at", "")})


async def get_session_history(request: Request) -> JSONResponse:
    session_id = request.path_params["session_id"]
    if not conversation_memory.session_exists(session_id):
        return JSONResponse({"detail": "Session not found"}, status_code=404)
    messages = conversation_memory.get_history(session_id)
    metadata = conversation_memory.get_session_metadata(session_id) or {}
    return JSONResponse({"session_id": session_id, "messages": messages, "metadata": metadata})


async def clear_session(request: Request) -> JSONResponse:
    session_id = request.path_params["session_id"]
    if not conversation_memory.session_exists(session_id):
        return JSONResponse({"detail": "Session not found"}, status_code=404)
    conversation_memory.clear_session(session_id)
    return JSONResponse({"status": "cleared", "session_id": session_id})


async def list_sessions(_request: Request) -> JSONResponse:
    sessions = conversation_memory.get_all_sessions()
    return JSONResponse({"sessions": sessions, "count": len(sessions)})


async def get_workflow_diagram(_request: Request) -> JSONResponse:
    diagram = orchestrator.get_workflow_diagram()
    return JSONResponse(
        {
            "diagram": diagram,
            "format": "mermaid",
            "description": "Multi-agent workflow with conditional routing",
        }
    )


async def get_database_stats(_request: Request) -> JSONResponse:
    conversation_stats = conversation_memory.get_stats()
    index, metadata, documents = load_faiss_index()
    faiss_stats = {
        "total_vectors": index.ntotal if index else 0,
        "total_documents": len(documents),
        "total_chunks": len(metadata),
    }
    return JSONResponse(
        {
            "conversations": conversation_stats,
            "documents": faiss_stats,
            "multi_docs": multi_doc_store.get_all_stats(),
        }
    )


routes = [
    Route("/health", health, methods=["GET"]),
    Route("/documents", list_documents, methods=["GET"]),
    Route("/documents/{doc_id:path}", delete_document, methods=["DELETE"]),
    Route("/upload", upload_file, methods=["POST"]),
    Route("/upload-v2", upload_file_v2, methods=["POST"]),
    Route("/ask", ask, methods=["POST"]),
    Route("/ask-v2", ask_multi_doc, methods=["POST"]),
    Route("/ask-agents", ask_with_agents, methods=["POST"]),
    Route("/sessions/create", create_session, methods=["POST"]),
    Route("/sessions/{session_id}/history", get_session_history, methods=["GET"]),
    Route("/sessions/{session_id}", clear_session, methods=["DELETE"]),
    Route("/sessions", list_sessions, methods=["GET"]),
    Route("/workflow/diagram", get_workflow_diagram, methods=["GET"]),
    Route("/stats", get_database_stats, methods=["GET"]),
]

app = Starlette(debug=False, routes=routes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
