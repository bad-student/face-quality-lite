"""End-to-end ONNX Runtime pipeline tests using programmatically generated valid static ONNX models.

Verifies the real ORT sessions, YuNet 12-head decoding, BlurLightNet 4-logit CPU sigmoid,
ArcFace L2 normalization + norm check, config loading, and all ErrorCode branches
without requiring external downloaded weights.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from face_pipeline import ErrorCode, FacePipeline, PipelineConfig  # noqa: E402
from face_pipeline.geometry_align import K_ARCFACE_DST  # noqa: E402


def _build_mock_yunet_12head_onnx(
    path: Path,
    detections: List[Tuple[float, float, float, float, float, np.ndarray]],
) -> None:
    """Create a valid static [1,3,320,320] ONNX with exact OpenCV Zoo YuNet 2023mar 12-head outputs.

    Each detection tuple is (cx, cy, bw, bh, score, landmarks_5x2) in 320x320 canvas coords.
    """
    strides = (8, 16, 32)
    outputs_info = []
    initializers = []
    nodes = []

    # Use a dummy ReduceSum on input so the graph is valid and depends on `input`
    zero_mul_init = numpy_helper.from_array(np.array([0.0], dtype=np.float32), name="zero_scale")
    initializers.append(zero_mul_init)
    nodes.append(helper.make_node("ReduceMean", inputs=["input"], outputs=["in_mean"], keepdims=0))
    nodes.append(helper.make_node("Mul", inputs=["in_mean", "zero_scale"], outputs=["in_zero"]))

    # Encode requested detections on stride 16 (20x20 grid)
    grid_by_stride = {}
    for s in strides:
        n_cells = (320 // s) * (320 // s)
        grid_by_stride[s] = {
            "cls": np.zeros((1, n_cells, 1), dtype=np.float32),
            "obj": np.zeros((1, n_cells, 1), dtype=np.float32),
            "bbox": np.zeros((1, n_cells, 4), dtype=np.float32),
            "kps": np.zeros((1, n_cells, 10), dtype=np.float32),
        }

    s = 16
    cols = 320 // s
    for cx, cy, bw, bh, score, lm in detections:
        gx = int(np.clip(cx // s, 0, cols - 1))
        gy = int(np.clip(cy // s, 0, cols - 1))
        idx = gy * cols + gx
        grid_by_stride[s]["cls"][0, idx, 0] = score
        grid_by_stride[s]["obj"][0, idx, 0] = score
        grid_by_stride[s]["bbox"][0, idx, 0] = cx / s - gx
        grid_by_stride[s]["bbox"][0, idx, 1] = cy / s - gy
        grid_by_stride[s]["bbox"][0, idx, 2] = float(np.log(max(bw / s, 1e-3)))
        grid_by_stride[s]["bbox"][0, idx, 3] = float(np.log(max(bh / s, 1e-3)))
        lm_rel = np.zeros((10,), dtype=np.float32)
        for k in range(5):
            lm_rel[2 * k] = lm[k, 0] / s - gx
            lm_rel[2 * k + 1] = lm[k, 1] / s - gy
        grid_by_stride[s]["kps"][0, idx] = lm_rel

    for prefix, dim in (("cls", 1), ("obj", 1), ("bbox", 4), ("kps", 10)):
        for st in strides:
            name = f"{prefix}_{st}"
            arr = grid_by_stride[st][prefix]
            c_name = f"const_{name}"
            initializers.append(numpy_helper.from_array(arr, name=c_name))
            nodes.append(helper.make_node("Add", inputs=[c_name, "in_zero"], outputs=[name]))
            outputs_info.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, list(arr.shape)))

    graph = helper.make_graph(
        nodes=nodes,
        name="mock_yunet_2023mar",
        inputs=[helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 320, 320])],
        outputs=outputs_info,
        initializer=initializers,
    )
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 12)])
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _build_mock_blurlight_onnx(path: Path, probs: Tuple[float, float, float, float]) -> None:
    """Create a valid static [1,3,112,112] -> [1,4] logits ONNX returning exact target probabilities."""
    p = np.clip(np.asarray(probs, dtype=np.float32), 1e-4, 1.0 - 1e-4)
    logits = np.log(p / (1.0 - p)).reshape(1, 4).astype(np.float32)

    initializers = [
        numpy_helper.from_array(np.array([0.0], dtype=np.float32), name="z"),
        numpy_helper.from_array(logits, name="c_logits"),
    ]
    nodes = [
        helper.make_node("ReduceMean", inputs=["input"], outputs=["m"], keepdims=0),
        helper.make_node("Mul", inputs=["m", "z"], outputs=["mz"]),
        helper.make_node("Add", inputs=["c_logits", "mz"], outputs=["logits"]),
    ]
    graph = helper.make_graph(
        nodes=nodes,
        name="mock_blurlight",
        inputs=[helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 112, 112])],
        outputs=[helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 4])],
        initializer=initializers,
    )
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 12)])
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _build_mock_arcface_onnx(path: Path, target_norm: float = 20.0, dim: int = 256) -> None:
    """Create a valid static [1,3,112,112] -> [1,256] raw embedding ONNX with controlled L2 norm."""
    vec = np.ones((1, dim), dtype=np.float32)
    vec = vec / np.linalg.norm(vec) * float(target_norm)

    initializers = [
        numpy_helper.from_array(np.array([0.0], dtype=np.float32), name="z"),
        numpy_helper.from_array(vec, name="c_emb"),
    ]
    nodes = [
        helper.make_node("ReduceMean", inputs=["input"], outputs=["m"], keepdims=0),
        helper.make_node("Mul", inputs=["m", "z"], outputs=["mz"]),
        helper.make_node("Add", inputs=["c_emb", "mz"], outputs=["embedding"]),
    ]
    graph = helper.make_graph(
        nodes=nodes,
        name="mock_arcface_256",
        inputs=[helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 112, 112])],
        outputs=[helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [1, dim])],
        initializer=initializers,
    )
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 12)])
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _make_even_skin_bgr(size: int = 320, y_left: int = 150, y_right: int = 150) -> np.ndarray:
    ycrcb = np.zeros((size, size, 3), dtype=np.uint8)
    ycrcb[:, : size // 2, 0] = y_left
    ycrcb[:, size // 2 :, 0] = y_right
    ycrcb[:, :, 1] = 152
    ycrcb[:, :, 2] = 105
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


class TestPipelineORT(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)
        self.img_clean = _make_even_skin_bgr(320, 150, 150)

        # Realistic YuNet-style frontal 5 landmarks (h_upper / h_lower ≈ 1.42) centered in 320x320
        yunet_frontal = K_ARCFACE_DST.copy()
        yunet_frontal[2, 1] = 75.5  # nose tip lower than MTCNN template (matches YuNet WIDER-FACE)
        self.lm_center = yunet_frontal * 1.4 + np.array([81.6, 81.6], dtype=np.float32)
        self.det_center = (160.0, 160.0, 150.0, 150.0, 0.92, self.lm_center)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _make_pipeline(
        self,
        detections: List[Tuple[float, float, float, float, float, np.ndarray]],
        bl_probs: Tuple[float, float, float, float] = (0.10, 0.50, 0.05, 0.05),
        feat_norm: float = 22.0,
        config_file: str = "configs/loose_static.yaml",
        min_feat_norm: float = 0.0,
    ) -> FacePipeline:
        yunet_p = self.tmp_dir / "yunet.onnx"
        bl_p = self.tmp_dir / "blurlight.onnx"
        arc_p = self.tmp_dir / "arcface.onnx"
        _build_mock_yunet_12head_onnx(yunet_p, detections)
        _build_mock_blurlight_onnx(bl_p, bl_probs)
        _build_mock_arcface_onnx(arc_p, target_norm=feat_norm, dim=256)

        cfg = PipelineConfig.from_file(REPO_ROOT / config_file)
        cfg.models.yunet = str(yunet_p)
        cfg.models.blurlight = str(bl_p)
        cfg.models.arcface = str(arc_p)
        cfg.detect.enable_auto_rotate = False
        cfg.feature.min_feature_norm = min_feat_norm
        return FacePipeline(cfg)

    def test_yaml_configs_load_cleanly(self) -> None:
        strict = PipelineConfig.from_file(REPO_ROOT / "configs/strict_stream.yaml")
        loose = PipelineConfig.from_file(REPO_ROOT / "configs/loose_static.yaml")
        self.assertTrue(loose.detect.enable_auto_rotate)
        self.assertLess(strict.quality.max_blur, loose.quality.max_blur)

    def test_happy_path_ok(self) -> None:
        pipe = self._make_pipeline([self.det_center], bl_probs=(0.12, 0.50, 0.02, 0.03), feat_norm=22.5)
        res = pipe.process_image(self.img_clean)
        self.assertTrue(res.ok)
        self.assertEqual(res.code, ErrorCode.OK)
        self.assertIsNotNone(res.embedding)
        self.assertEqual(res.embedding.shape, (256,))
        self.assertAlmostEqual(float(np.linalg.norm(res.embedding)), 1.0, places=5)
        self.assertAlmostEqual(res.feature_norm or 0.0, 22.5, places=3)
        self.assertEqual(res.aligned_112.shape, (112, 112, 3))

    def test_all_quality_and_geometry_error_codes(self) -> None:
        # NO_FACE
        res = self._make_pipeline([]).process_image(self.img_clean)
        self.assertEqual(res.code, ErrorCode.NO_FACE)

        # MULTIPLE_FACES (two comparable faces)
        det2 = (70.0, 160.0, 140.0, 140.0, 0.90, self.lm_center - np.array([80.0, 0.0], dtype=np.float32))
        res = self._make_pipeline([self.det_center, det2]).process_image(self.img_clean)
        self.assertEqual(res.code, ErrorCode.MULTIPLE_FACES)

        # Background small passerby should be ignored (area ratio > 3.0) -> OK!
        bystander = (30.0, 40.0, 40.0, 40.0, 0.85, K_ARCFACE_DST * 0.35 + np.array([10.0, 20.0], dtype=np.float32))
        res = self._make_pipeline([self.det_center, bystander]).process_image(self.img_clean)
        self.assertEqual(res.code, ErrorCode.OK)

        # LOW_RES
        tiny = (160.0, 160.0, 50.0, 50.0, 0.90, K_ARCFACE_DST * 0.45 + np.array([135.0, 135.0], dtype=np.float32))
        res = self._make_pipeline([tiny]).process_image(self.img_clean)
        self.assertEqual(res.code, ErrorCode.LOW_RES)

        # POSE_ERR (large yaw: nose shifted near right eye)
        yaw_lm = self.lm_center.copy()
        yaw_lm[2, 0] = yaw_lm[1, 0]
        res = self._make_pipeline([(160.0, 160.0, 150.0, 150.0, 0.92, yaw_lm)]).process_image(self.img_clean)
        self.assertEqual(res.code, ErrorCode.POSE_ERR)

        # BLURRY
        res = self._make_pipeline([self.det_center], bl_probs=(0.65, 0.50, 0.02, 0.02)).process_image(self.img_clean)
        self.assertEqual(res.code, ErrorCode.BLURRY)

        # BAD_ILLUMINATION
        res = self._make_pipeline([self.det_center], bl_probs=(0.10, 0.93, 0.02, 0.02)).process_image(self.img_clean)
        self.assertEqual(res.code, ErrorCode.BAD_ILLUMINATION)

        # OCCLUDED_EYE (sunglasses)
        res = self._make_pipeline([self.det_center], bl_probs=(0.10, 0.50, 0.85, 0.05)).process_image(self.img_clean)
        self.assertEqual(res.code, ErrorCode.OCCLUDED_EYE)

        # OCCLUDED_MOUTH (surgical mask)
        res = self._make_pipeline([self.det_center], bl_probs=(0.10, 0.50, 0.05, 0.91)).process_image(self.img_clean)
        self.assertEqual(res.code, ErrorCode.OCCLUDED_MOUTH)

        # ASYMMETRIC_LIGHT
        yinyang_img = _make_even_skin_bgr(320, y_left=25, y_right=80)
        res = self._make_pipeline([self.det_center]).process_image(yinyang_img)
        self.assertEqual(res.code, ErrorCode.ASYMMETRIC_LIGHT)

        # Dual-tier detection score: blurry face with det score 0.58 reports BLURRY (not NO_FACE!)
        low_det = (160.0, 160.0, 150.0, 150.0, 0.58, self.lm_center)
        res = self._make_pipeline([low_det], bl_probs=(0.75, 0.50, 0.02, 0.02)).process_image(self.img_clean)
        self.assertEqual(res.code, ErrorCode.BLURRY)

        # Clean face with det score 0.58 (< high_score 0.70) reports LOW_DET_SCORE
        res = self._make_pipeline([low_det], bl_probs=(0.10, 0.50, 0.02, 0.02)).process_image(self.img_clean)
        self.assertEqual(res.code, ErrorCode.LOW_DET_SCORE)

        # LOW_QUALITY_FEATURE (AdaFace norm fallback)
        res = self._make_pipeline([self.det_center], feat_norm=8.0, min_feat_norm=14.0).process_image(self.img_clean)
        self.assertEqual(res.code, ErrorCode.LOW_QUALITY_FEATURE)

    def test_config_unknown_key_warning_and_cwd_independent_paths(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            PipelineConfig.from_dict({"quality": {"max_yinyang_typo": 0.1}, "unknown_sec": {}})
        messages = [str(w.message) for w in caught]
        self.assertTrue(any("max_yinyang_typo" in m for m in messages))
        self.assertTrue(any("unknown_sec" in m for m in messages))

        # Verify from_file resolves relative weights/ paths even when CWD is outside the repo
        orig_cwd = Path.cwd()
        try:
            os.chdir(self.tmp_dir)
            cfg = PipelineConfig.from_file(REPO_ROOT / "configs/loose_static.yaml")
            if (REPO_ROOT / "weights/yunet_320x320.onnx").exists():
                self.assertTrue(Path(cfg.models.yunet).is_file())
        finally:
            os.chdir(orig_cwd)

    def test_quality_gate_disabled_at_exact_boundary(self) -> None:
        # Even if a model saturates occ_mouth to exact 1.0 in float32, setting max_occ_mouth=1.0 disables gate
        pipe = self._make_pipeline([self.det_center], bl_probs=(0.10, 0.50, 0.02, 0.9999999))
        pipe.cfg.quality.max_occ_mouth = 1.0
        res = pipe.process_image(self.img_clean)
        self.assertEqual(res.code, ErrorCode.OK)


if __name__ == "__main__":
    unittest.main()
