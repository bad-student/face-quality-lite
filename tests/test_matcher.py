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
            with np.load(idx_path, allow_pickle=False) as raw:
                self.assertEqual(raw["ids"].dtype.kind, "U")
            reloaded = FaceGallery.load(idx_path)
            self.assertEqual(len(reloaded), 2)
            self.assertEqual(reloaded.dim, 512)
            hits2 = reloaded.search(v_alice_query, top_k=1, threshold=0.40)
            self.assertEqual(hits2[0].person_id, "alice")
            self.assertAlmostEqual(hits2[0].score, hits[0].score, places=5)

            # Custom non-.npz suffix must write to the exact path without appending .npz
            custom_path = Path(tmp) / "gallery.idx"
            gal.save(custom_path)
            self.assertTrue(custom_path.is_file())
            self.assertEqual(len(FaceGallery.load(custom_path)), 2)

            # Empty gallery round-trip
            empty_path = Path(tmp) / "empty.npz"
            FaceGallery().save(empty_path)
            self.assertEqual(len(FaceGallery.load(empty_path)), 0)

    def test_dimension_mismatch_raises(self) -> None:
        a = np.ones(256, dtype=np.float32)
        b = np.ones(512, dtype=np.float32)
        with self.assertRaises(ValueError):
            cosine_similarity(a, b)

        gal = FaceGallery()
        gal.add("alice", a)
        with self.assertRaises(ValueError):
            gal.add("bob", b)
        with self.assertRaises(ValueError):
            gal.search(b)


if __name__ == "__main__":
    unittest.main()
