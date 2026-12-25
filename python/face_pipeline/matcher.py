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
    """Compute cosine similarity between two L2-normalized embeddings."""
    a = np.asarray(emb_a, dtype=np.float32).reshape(-1)
    b = np.asarray(emb_b, dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


class FaceGallery:
    """In-memory vectorized 1:N face feature gallery with .npz save/load."""

    def __init__(self) -> None:
        self._ids: List[str] = []
        self._vectors: List[np.ndarray] = []
        self._matrix: Optional[np.ndarray] = None  # shape (N, D) float32 L2-normalized

    def __len__(self) -> int:
        return len(self._ids)

    def add(self, person_id: str, embedding: np.ndarray) -> None:
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-12:
            raise ValueError("Cannot register zero-norm embedding")
        self._ids.append(str(person_id))
        self._vectors.append(vec / norm)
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
        q = q / (float(np.linalg.norm(q)) + 1e-12)

        scores = mat @ q  # (N,)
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
        np.savez(p, ids=np.array(self._ids, dtype=object), embeddings=mat)

    @classmethod
    def load(cls, path: str | Path) -> "FaceGallery":
        data = np.load(path, allow_pickle=True)
        gallery = cls()
        ids = data["ids"].tolist()
        embs = data["embeddings"]
        for pid, vec in zip(ids, embs):
            gallery.add(str(pid), vec)
        return gallery
