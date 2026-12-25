"""Unit tests for 1:1 cosine similarity and 1:N FaceGallery search/save/load."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from face_pipeline.matcher import FaceGallery, cosine_similarity  # noqa: E402


class TestMatcher(unittest.TestCase):
    def test_cosine_similarity(self) -> None:
        a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self.assertAlmostEqual(cosine_similarity(a, a), 1.0, places=5)
        self.assertAlmostEqual(cosine_similarity(a, b), 0.0, places=5)
        self.assertAlmostEqual(cosine_similarity(a, -a), -1.0, places=5)

    def test_gallery_search_and_persistence(self) -> None:
        rng = np.random.default_rng(42)
        v_alice = rng.normal(size=512).astype(np.float32)
        v_bob = rng.normal(size=512).astype(np.float32)
        v_alice_query = v_alice + 0.1 * rng.normal(size=512).astype(np.float32)

        gal = FaceGallery()
        gal.add("alice", v_alice)
        gal.add("bob", v_bob)
        self.assertEqual(len(gal), 2)

        hits = gal.search(v_alice_query, top_k=2, threshold=0.40)
        self.assertEqual(hits[0].person_id, "alice")
        self.assertTrue(hits[0].matched)
        self.assertGreater(hits[0].score, 0.90)

        with tempfile.TemporaryDirectory() as tmp:
            idx_path = Path(tmp) / "gallery.npz"
            gal.save(idx_path)
            reloaded = FaceGallery.load(idx_path)
            self.assertEqual(len(reloaded), 2)
            hits2 = reloaded.search(v_alice_query, top_k=1, threshold=0.40)
            self.assertEqual(hits2[0].person_id, "alice")
            self.assertAlmostEqual(hits2[0].score, hits[0].score, places=5)


if __name__ == "__main__":
    unittest.main()
