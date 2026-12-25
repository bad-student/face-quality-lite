"""Lightweight 1:1 verification and 1:N vectorized gallery matching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class MatchHit:
    person_id: str
    score: float
    matched: bool


def cosine_similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Compute cosine similarity between two embeddings of identical dimensionality."""
    a = np.asarray(emb_a, dtype=np.float32).reshape(-1)
    b = np.asarray(emb_b, dtype=np.float32).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"Embedding dimension mismatch: {a.size} vs {b.size}")
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if not np.isfinite(denom) or denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


class FaceGallery:
    """In-memory vectorized 1:N face feature gallery with pickle-free .npz save/load."""

    def __init__(self) -> None:
        self._ids: List[str] = []
        self._vectors: List[np.ndarray] = []
        self._matrix: Optional[np.ndarray] = None  # shape (N, D) float32 L2-normalized
        self._dim: Optional[int] = None

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def dim(self) -> Optional[int]:
        return self._dim

    def add(self, person_id: str, embedding: np.ndarray) -> None:
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vec.size == 0:
            raise ValueError("Cannot register empty embedding")
        if self._dim is None:
            self._dim = int(vec.size)
        elif vec.size != self._dim:
            raise ValueError(f"Embedding dimension mismatch: expected {self._dim}, got {vec.size}")

        norm = float(np.linalg.norm(vec))
        if not np.isfinite(norm) or norm < 1e-12:
            raise ValueError("Cannot register zero-norm or non-finite embedding")
        self._ids.append(str(person_id))
        self._vectors.append((vec / norm).astype(np.float32))
        self._matrix = None

    def _ensure_matrix(self) -> np.ndarray:
        if self._matrix is None:
            if not self._vectors:
                return np.empty((0, 0), dtype=np.float32)
            self._matrix = np.stack(self._vectors, axis=0).astype(np.float32)
        return self._matrix

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        threshold: float = 0.40,
    ) -> List[MatchHit]:
        """Return Top-K gallery matches sorted by descending cosine similarity."""
        if not self._ids:
            return []
        mat = self._ensure_matrix()
        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if self._dim is not None and q.size != self._dim:
            raise ValueError(f"Query embedding dimension mismatch: expected {self._dim}, got {q.size}")
        q_norm = float(np.linalg.norm(q))
        if not np.isfinite(q_norm) or q_norm < 1e-12:
            scores = np.zeros((len(self._ids),), dtype=np.float32)
        else:
            scores = mat @ (q / q_norm)  # (N,)

        k = min(max(1, top_k), len(self._ids))
        top_idx = np.argsort(scores)[::-1][:k]
        return [
            MatchHit(
                person_id=self._ids[int(i)],
                score=float(scores[int(i)]),
                matched=bool(scores[int(i)] >= threshold),
            )
            for i in top_idx
        ]

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        mat = self._ensure_matrix()
        ids_arr = np.asarray(self._ids, dtype=np.str_) if self._ids else np.empty((0,), dtype="<U1")
        with open(p, "wb") as f:
            np.savez(f, ids=ids_arr, embeddings=mat)

    @classmethod
    def load(cls, path: str | Path) -> "FaceGallery":
        with np.load(path, allow_pickle=False) as data:
            ids = [str(x) for x in data["ids"].tolist()]
            embs = np.asarray(data["embeddings"], dtype=np.float32)

        gallery = cls()
        if not ids:
            return gallery
        if embs.ndim != 2 or embs.shape[0] != len(ids):
            raise ValueError(
                f"Corrupted gallery file: ids length ({len(ids)}) does not match embeddings shape {embs.shape}"
            )
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms)) or np.any(norms < 1e-12):
            raise ValueError("Gallery file contains zero-norm or non-finite embeddings")
        normed = (embs / norms).astype(np.float32)
        gallery._ids = ids
        gallery._matrix = normed
        gallery._vectors = [normed[i] for i in range(normed.shape[0])]
        gallery._dim = int(normed.shape[1])
        return gallery
