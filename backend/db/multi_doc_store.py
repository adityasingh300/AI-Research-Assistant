"""Multi-Document Vector Store managing separate per-document indices."""

from __future__ import annotations

import os
import pickle
import shutil
from typing import Dict, List, Optional, Tuple

import numpy as np
from db.vector_backend import load_vector_index, save_vector_index
from utils.logger import db_logger


class MultiDocumentStore:
    """Manages multiple vector indices, one per document."""

    def __init__(self, base_path: str = "db/documents") -> None:
        self.base_path = base_path
        os.makedirs(base_path, exist_ok=True)
        db_logger.info(f"Initialized MultiDocumentStore at: {base_path}")

    def _get_document_path(self, doc_id: str) -> str:
        safe_doc_id = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in doc_id)
        return os.path.join(self.base_path, safe_doc_id)

    def save_document_index(self, doc_id: str, index, metadata: List[Dict], doc_info: Dict) -> None:
        doc_path = self._get_document_path(doc_id)
        os.makedirs(doc_path, exist_ok=True)

        save_vector_index(index, os.path.join(doc_path, "index.bin"))
        with open(os.path.join(doc_path, "metadata.pkl"), "wb") as f:
            pickle.dump(metadata, f)
        with open(os.path.join(doc_path, "info.pkl"), "wb") as f:
            pickle.dump(doc_info, f)

        db_logger.info(f"Saved document index: {doc_id} | Vectors: {index.ntotal}")

    def load_document_index(self, doc_id: str) -> Tuple[Optional[object], List[Dict], Dict]:
        doc_path = self._get_document_path(doc_id)
        index_file = os.path.join(doc_path, "index.bin")
        meta_file = os.path.join(doc_path, "metadata.pkl")
        info_file = os.path.join(doc_path, "info.pkl")

        if not os.path.exists(index_file):
            return None, [], {}

        index = load_vector_index(index_file)
        with open(meta_file, "rb") as f:
            metadata = pickle.load(f)
        with open(info_file, "rb") as f:
            doc_info = pickle.load(f)

        return index, metadata, doc_info

    def document_exists(self, doc_id: str) -> bool:
        return os.path.exists(os.path.join(self._get_document_path(doc_id), "index.bin"))

    def delete_document(self, doc_id: str) -> bool:
        doc_path = self._get_document_path(doc_id)
        if not os.path.exists(doc_path):
            return False
        shutil.rmtree(doc_path)
        db_logger.info(f"Deleted document index: {doc_id}")
        return True

    def list_documents(self) -> List[Dict]:
        documents: List[Dict] = []
        if not os.path.exists(self.base_path):
            return documents
        for doc_dir in sorted(os.listdir(self.base_path)):
            info_file = os.path.join(self.base_path, doc_dir, "info.pkl")
            if os.path.exists(info_file):
                with open(info_file, "rb") as f:
                    doc_info = pickle.load(f)
                doc_info["doc_id"] = doc_dir
                documents.append(doc_info)
        return documents

    def search_documents(
        self,
        doc_ids: List[str],
        query_vector: np.ndarray,
        top_k: int = 5,
    ) -> Tuple[List[str], List[str], List[float]]:
        if not doc_ids:
            doc_ids = [doc["doc_id"] for doc in self.list_documents()]

        all_results: list[tuple[str, str, float]] = []
        if len(query_vector.shape) == 1:
            query_vector = query_vector.reshape(1, -1)

        for doc_id in doc_ids:
            index, metadata, _ = self.load_document_index(doc_id)
            if index is None or index.ntotal == 0:
                continue

            distances, indices = index.search(query_vector.astype("float32"), min(top_k * 2, index.ntotal))
            for dist, idx in zip(distances[0], indices[0]):
                if idx < len(metadata):
                    chunk_data = metadata[idx]
                    all_results.append((chunk_data["chunk"], chunk_data.get("source", doc_id), float(dist)))

        all_results.sort(key=lambda x: x[2])
        top_results = all_results[:top_k]
        return (
            [r[0] for r in top_results],
            [r[1] for r in top_results],
            [r[2] for r in top_results],
        )

    def get_document_stats(self, doc_id: str) -> Optional[Dict]:
        index, metadata, doc_info = self.load_document_index(doc_id)
        if index is None:
            return None
        return {
            "doc_id": doc_id,
            "total_vectors": index.ntotal,
            "total_chunks": len(metadata),
            "dimension": index.d,
            "file_type": doc_info.get("file_type", "unknown"),
            "upload_date": doc_info.get("upload_date", "unknown"),
            "characters": doc_info.get("characters", 0),
        }

    def get_all_stats(self) -> Dict:
        documents = self.list_documents()
        total_vectors = 0
        total_chunks = 0
        doc_stats = []
        for doc in documents:
            stats = self.get_document_stats(doc["doc_id"])
            if stats:
                total_vectors += stats["total_vectors"]
                total_chunks += stats["total_chunks"]
                doc_stats.append(stats)
        return {
            "total_documents": len(documents),
            "total_vectors": total_vectors,
            "total_chunks": total_chunks,
            "documents": doc_stats,
        }


multi_doc_store = MultiDocumentStore()
