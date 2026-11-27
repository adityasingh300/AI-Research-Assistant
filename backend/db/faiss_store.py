"""Legacy single-index vector store with FAISS / NumPy backend."""

from __future__ import annotations

import os
import pickle

import numpy as np
from db.vector_backend import load_vector_index, save_vector_index
from utils.logger import db_logger

VECTOR_DB_PATH = os.getenv("VECTOR_DB_PATH", "db/faiss_index")
DOCUMENTS_PATH = VECTOR_DB_PATH + "_documents.pkl"


def save_faiss_index(index, metadata, documents=None):
    db_logger.info(f"Saving vector index: {index.ntotal} vectors, {len(metadata)} metadata entries")
    os.makedirs(os.path.dirname(VECTOR_DB_PATH) or ".", exist_ok=True)
    save_vector_index(index, VECTOR_DB_PATH + ".bin")

    with open(VECTOR_DB_PATH + "_meta.pkl", "wb") as f:
        pickle.dump(metadata, f)

    if documents is not None:
        with open(DOCUMENTS_PATH, "wb") as f:
            pickle.dump(documents, f)


def load_faiss_index():
    if not os.path.exists(VECTOR_DB_PATH + ".bin"):
        return None, [], []

    index = load_vector_index(VECTOR_DB_PATH + ".bin")
    with open(VECTOR_DB_PATH + "_meta.pkl", "rb") as f:
        metadata = pickle.load(f)

    documents = []
    if os.path.exists(DOCUMENTS_PATH):
        with open(DOCUMENTS_PATH, "rb") as f:
            documents = pickle.load(f)

    return index, metadata, documents


def get_documents():
    if os.path.exists(DOCUMENTS_PATH):
        with open(DOCUMENTS_PATH, "rb") as f:
            return pickle.load(f)
    return []


def search_faiss(query_vector, top_k=5):
    index, metadata, _ = load_faiss_index()
    if index is None:
        return []

    if len(query_vector.shape) == 1:
        query_vector = query_vector.reshape(1, -1)

    _, indices = index.search(query_vector.astype("float32"), top_k)
    chunks = []
    for i in indices[0]:
        if i < len(metadata):
            chunks.append(metadata[i]["chunk"])
    return chunks
