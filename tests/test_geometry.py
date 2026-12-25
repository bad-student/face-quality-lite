"""Unit tests for 5-point geometry, pose estimation, Umeyama alignment, and safe boundary."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from face_pipeline.geometry_align import (  # noqa: E402
    K_ARCFACE_DST,
    align_face_112,
    check_safe_boundary,
    compute_pose_score,
    estimate_pose_5pt,
    estimate_umeyama_2d,
)


class TestGeometryAlign(unittest.TestCase):
    def test_frontal_template_pose_is_near_zero(self) -> None:
        # K_ARCFACE_DST itself has inherent h_upper/h_lower = 0.98
        pose = estimate_pose_5pt(K_ARCFACE_DST, pitch_zero_ratio=0.98)
        self.assertTrue(pose.valid)
        self.assertAlmostEqual(pose.roll, 0.0, delta=0.5)
        self.assertAlmostEqual(pose.yaw, 0.0, delta=0.5)
        self.assertAlmostEqual(pose.pitch, 0.0, delta=0.5)
        self.assertGreater(pose.score, 0.98)

    def test_roll_invariant_yaw_and_pitch(self) -> None:
        # Rotate K_ARCFACE_DST by +20 degrees around center (56, 56)
        theta = np.radians(20.0)
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float32)
        center = np.array([56.0, 56.0], dtype=np.float32)
        rotated_lm = (K_ARCFACE_DST - center) @ rot.T + center

        pose = estimate_pose_5pt(rotated_lm, pitch_zero_ratio=0.98)
        self.assertTrue(pose.valid)
        self.assertAlmostEqual(pose.roll, 20.0, delta=0.5)
        self.assertAlmostEqual(pose.yaw, 0.0, delta=0.5)
        self.assertAlmostEqual(pose.pitch, 0.0, delta=0.5)

    def test_inverted_nose_above_eyes_is_invalid(self) -> None:
        bad_lm = K_ARCFACE_DST.copy()
        bad_lm[2, 1] = 30.0  # Nose tip above eye line
        pose = estimate_pose_5pt(bad_lm)
        self.assertFalse(pose.valid)
        self.assertEqual(pose.score, 0.0)

    def test_yaw_penalized_more_than_roll(self) -> None:
        s_roll_only = compute_pose_score(roll=20.0, yaw=0.0, pitch=0.0, max_roll=20.0, max_yaw=20.0, max_pitch=20.0)
        s_yaw_only = compute_pose_score(roll=0.0, yaw=20.0, pitch=0.0, max_roll=20.0, max_yaw=20.0, max_pitch=20.0)
        self.assertGreater(s_roll_only, s_yaw_only)

    def test_umeyama_exact_recovery_and_boundary(self) -> None:
        # Place face at scale 2.0 centered inside a 400x400 image
        src_lm = K_ARCFACE_DST * 2.0 + np.array([90.0, 90.0], dtype=np.float32)
        mat = estimate_umeyama_2d(src_lm, K_ARCFACE_DST)
        ones = np.ones((5, 1), dtype=np.float32)
        mapped = np.hstack([src_lm, ones]) @ mat.T
        max_err = float(np.max(np.abs(mapped - K_ARCFACE_DST)))
        self.assertLess(max_err, 1e-4)

        self.assertTrue(check_safe_boundary(mat, img_w=400, img_h=400))

        # Shift face halfway off the left edge -> should fail safe boundary
        clipped_lm = K_ARCFACE_DST * 2.0 + np.array([-40.0, 90.0], dtype=np.float32)
        mat_clipped = estimate_umeyama_2d(clipped_lm, K_ARCFACE_DST)
        self.assertFalse(check_safe_boundary(mat_clipped, img_w=400, img_h=400))

        # Smoke test align_face_112 output shape
        dummy_img = np.full((400, 400, 3), 128, dtype=np.uint8)
        aligned, _ = align_face_112(dummy_img, src_lm)
        self.assertEqual(aligned.shape, (112, 112, 3))
        self.assertEqual(aligned.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
