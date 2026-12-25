"""Unit tests for Stage 2B relative-contrast yinyang check with YCrCb skin filtering."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from face_pipeline.quality_yinyang import compute_yinyang  # noqa: E402


def _make_skin_face(y_left: int, y_right: int) -> np.ndarray:
    """Create a 112x112 RGB image whose left/right halves have exact YCrCb skin luminance."""
    ycrcb = np.zeros((112, 112, 3), dtype=np.uint8)
    ycrcb[:, :56, 0] = y_left
    ycrcb[:, 56:, 0] = y_right
    ycrcb[:, :, 1] = 152  # typical skin Cr
    ycrcb[:, :, 2] = 105  # typical skin Cb
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)


class TestYinYang(unittest.TestCase):
    def test_dim_strong_yinyang_is_caught(self) -> None:
        # 2.6x shadow ratio in dim light (25 vs 65) should trigger strong yinyang (> 0.18)
        img = _make_skin_face(25, 65)
        res = compute_yinyang(img, eps=20.0, use_skin_mask=True)
        self.assertGreater(res.yinyang, 0.25)

    def test_bright_gentle_side_light_is_not_false_rejected(self) -> None:
        # Gentle 1.24x contrast in bright office light (165 vs 205) should stay below strict 0.14
        img = _make_skin_face(165, 205)
        res = compute_yinyang(img, eps=20.0, use_skin_mask=True)
        self.assertLess(res.yinyang, 0.12)

    def test_skin_mask_filters_hair_strand_on_one_cheek(self) -> None:
        # Evenly lit cheeks (150 vs 150), but dark non-skin blue/black strip covers 40% of left cheek
        img = _make_skin_face(150, 150)
        img[60:83, 28:35] = (15, 25, 90)  # non-skin dark strip on outer left cheek
        res = compute_yinyang(img, eps=20.0, use_skin_mask=True, min_skin_ratio=0.35)
        self.assertLess(res.yinyang, 0.03)
        self.assertLess(res.skin_ratio_l, 0.8)
        self.assertGreater(res.skin_ratio_r, 0.95)

    def test_deep_shadow_chroma_collapse_is_caught(self) -> None:
        # Physical cast shadow (0.08x brightness) covering ~61% of left cheek collapses Cr to 129 (<130).
        # Must NOT be discarded as non-skin.
        lit_skin = np.array([210, 165, 145], dtype=np.uint8)
        shadow_skin = np.clip(lit_skin.astype(np.float32) * 0.08, 0, 255).astype(np.uint8)
        img = np.broadcast_to(lit_skin, (112, 112, 3)).copy()
        img[60:83, 28:39] = shadow_skin  # 11/18 = 61% shadowed, 39% lit
        res = compute_yinyang(img, eps=20.0, use_skin_mask=True, min_skin_ratio=0.35)
        self.assertGreater(res.yinyang, 0.50)

    def test_blown_out_glare_chroma_collapse_is_caught(self) -> None:
        # Specular/window highlight clipping covering ~61% of left cheek collapses Cr/Cb toward 128.
        normal_skin = np.array([150, 115, 98], dtype=np.uint8)
        glare = np.array([255, 255, 250], dtype=np.uint8)
        img = np.broadcast_to(normal_skin, (112, 112, 3)).copy()
        img[60:83, 28:39] = glare
        res = compute_yinyang(img, eps=20.0, use_skin_mask=True, min_skin_ratio=0.35)
        self.assertGreater(res.yinyang, 0.25)


if __name__ == "__main__":
    unittest.main()
