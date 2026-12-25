"""Unit tests for pure OpenCV+NumPy BlurLightNet synthetic degradation & occlusion engine."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from train.blurlight.degradations import (  # noqa: E402
    DegradationConfig,
    apply_blur,
    apply_exposure,
    apply_eye_occlusion,
    apply_mouth_occlusion,
    synthesize_sample,
)


class TestDegradations(unittest.TestCase):
    def setUp(self) -> None:
        # Synthetic textured 112x112 RGB face-like canvas
        y = np.linspace(80, 180, 112, dtype=np.float32)[:, None]
        x = np.linspace(100, 160, 112, dtype=np.float32)[None, :]
        r = np.clip(y + 0.3 * x, 0, 255)
        g = np.clip(0.8 * y + 0.2 * x, 0, 255)
        b = np.clip(0.65 * y + 0.15 * x, 0, 255)
        self.clean = np.stack([r, g, b], axis=2).astype(np.uint8)
        self.rng = np.random.default_rng(1234)

    def test_eye_and_mouth_occlusion_modify_target_regions(self) -> None:
        eye_img = apply_eye_occlusion(self.clean, self.rng)
        self.assertEqual(eye_img.shape, (112, 112, 3))
        # Eye band y in [42, 62] must change noticeably
        eye_diff = float(np.mean(np.abs(eye_img[42:62, 20:92].astype(np.float32) - self.clean[42:62, 20:92].astype(np.float32))))
        self.assertGreater(eye_diff, 5.0)

        mouth_img = apply_mouth_occlusion(self.clean, self.rng)
        self.assertEqual(mouth_img.shape, (112, 112, 3))
        mouth_diff = float(np.mean(np.abs(mouth_img[70:108, 24:88].astype(np.float32) - self.clean[70:108, 24:88].astype(np.float32))))
        self.assertGreater(mouth_diff, 5.0)

    def test_skin_hand_eye_and_mouth_occlusion(self) -> None:
        # Draw high-contrast eyes & mouth on clean canvas so same-subject skin hand clearly occludes them
        face = self.clean.copy()
        face[46:58, 30:46] = (20, 20, 25)
        face[46:58, 66:82] = (20, 20, 25)
        face[86:98, 40:72] = (175, 55, 65)

        eye_hand = apply_eye_occlusion(face, np.random.default_rng(7), style="skin_hand")
        self.assertEqual(eye_hand.shape, (112, 112, 3))
        self.assertEqual(eye_hand.dtype, np.uint8)
        eye_diff = float(np.mean(np.abs(eye_hand[44:60, 24:88].astype(np.float32) - face[44:60, 24:88].astype(np.float32))))
        self.assertGreater(eye_diff, 8.0)

        mouth_hand = apply_mouth_occlusion(face, np.random.default_rng(9), style="skin_hand")
        self.assertEqual(mouth_hand.shape, (112, 112, 3))
        self.assertEqual(mouth_hand.dtype, np.uint8)
        mouth_diff = float(np.mean(np.abs(mouth_hand[80:104, 34:78].astype(np.float32) - face[80:104, 34:78].astype(np.float32))))
        self.assertGreater(mouth_diff, 10.0)
        # Mouth-hand occlusion must not leak up into eye band (y in [44, 58]) across seeds
        for sd in range(20):
            mh = apply_mouth_occlusion(face, np.random.default_rng(sd), style="skin_hand")
            eye_leak = float(np.mean(np.abs(mh[44:56, 30:82].astype(np.float32) - face[44:56, 30:82].astype(np.float32))))
            self.assertLess(eye_leak, 1.0)

    def test_blur_and_exposure_label_ranges(self) -> None:
        for _ in range(30):
            b_img, y_blur = apply_blur(self.clean, self.rng)
            self.assertEqual(b_img.shape, (112, 112, 3))
            self.assertGreaterEqual(y_blur, 0.0)
            self.assertLessEqual(y_blur, 1.0)

            l_img, y_light = apply_exposure(self.clean, self.rng)
            self.assertEqual(l_img.shape, (112, 112, 3))
            self.assertGreaterEqual(y_light, 0.0)
            self.assertLessEqual(y_light, 1.0)

    def test_synthesize_sample_clean_anchor(self) -> None:
        clean_cfg = DegradationConfig(
            prob_occ_eye=0.0,
            prob_occ_mouth=0.0,
            prob_blur=0.0,
            prob_light=0.0,
            prob_noise=0.0,
            prob_jpeg=0.0,
            prob_border_pad=0.0,
            prob_hflip=0.0,
        )
        out, targets = synthesize_sample(self.clean, self.rng, clean_cfg)
        np.testing.assert_array_equal(out, self.clean)
        self.assertEqual(targets["blur"], 0.0)
        self.assertEqual(targets["light"], 0.5)
        self.assertEqual(targets["occ_eye"], 0.0)
        self.assertEqual(targets["occ_mouth"], 0.0)

    def test_synthesize_sample_full_random(self) -> None:
        cfg = DegradationConfig()
        for _ in range(50):
            out, t = synthesize_sample(self.clean, self.rng, cfg)
            self.assertEqual(out.shape, (112, 112, 3))
            self.assertEqual(out.dtype, np.uint8)
            self.assertTrue(0.0 <= t["blur"] <= 1.0)
            self.assertTrue(0.0 <= t["light"] <= 1.0)
            self.assertIn(t["occ_eye"], (0.0, 1.0))
            self.assertIn(t["occ_mouth"], (0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
