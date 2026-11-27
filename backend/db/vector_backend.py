"""Cross-environment vector index backend (FAISS with NumPy FlatL2 fallback)."""

from __future__ import annotations

import pickle
from typing import Tuple

import numpy as np

try:
    import faiss as _faiss  # type: ignore

    HAS_FAISS = True
except ImportError:
    _faiss = None
    HAS_FAISS = False


class NumpyFlatL2Index:
    """Drop-in replacement for faiss.IndexFlatL2 using vectorized NumPy squared L2 distances."""

    def __init__(self, d: int) -> None:
        self.d = int(d)
        self._vectors = np.empty((0, self.d), dtype=np.float32)

    @property
    def ntotal(self) -> int:
        return int(self._vectors.shape[0])

    def add(self, vectors: np.ndarray) -> None:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != self.d:
            raise ValueError(f"Expected vector dim {self.d}, got {arr.shape[1]}")
        self._vectors = np.vstack([self._vectors, arr]) if self.ntotal else arr

    def search(self, query_vectors: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        q = np.asarray(query_vectors, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if self.ntotal == 0 or k <= 0:
            return np.empty((q.shape[0], 0), dtype=np.float32), np.empty((q.shape[0], 0), dtype=np.int64)

        k_eff = min(k, self.ntotal)
        # Squared Euclidean distance ||q - x||^2
        dists = np.sum((self._vectors[None, :, :] - q[:, None, :]) ** 2, axis=2)
        idx = np.argsort(dists, axis=1)[:, :k_eff]
        sorted_dists = np.take_along_axis(dists, idx, axis=1)
        return sorted_dists.astype(np.float32), idx.astype(np.int64)


def create_flat_l2_index(dim: int):
    if HAS_FAISS:
        return _faiss.IndexFlatL2(dim)
    return NumpyFlatL2Index(dim)


def save_vector_index(index, filepath: str) -> None:
    if HAS_FAISS and not isinstance(index, NumpyFlatL2Index):
        _faiss.write_index(index, filepath)
    else:
        with open(filepath, "wb") as f:
            pickle.dump(index, f)


def load_vector_index(filepath: str):
    if HAS_FAISS:
        try:
            return _faiss.read_index(filepath)
        except Exception:
            pass
    with open(filepath, "rb") as f:
        return pickle.load(f)
