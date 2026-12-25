"""Stage 2A: BlurLightNet ONNX Runtime wrapper (blur, exposure, eye & mouth occlusion)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import onnxruntime as ort


@dataclass
class BlurLightOutput:
    blur: float
    light: float
    occ_eye: float
    occ_mouth: float


def _sigmoid_fp32(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(x.astype(np.float64), -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-x_clipped))).astype(np.float32)


def preprocess_aligned_112(aligned_rgb_112: np.ndarray) -> np.ndarray:
    """Shared NCHW float32 preprocessing for Stage 2A & Stage 3: RGB (x - 127.5) / 128.0."""
    blob = (aligned_rgb_112.astype(np.float32) - 127.5) / 128.0
    return np.transpose(blob, (2, 0, 1))[None, ...]


class BlurLightQuality:
    """ONNX Runtime inference for BlurLightNet (supports 4-logit or legacy 2-output models)."""

    def __init__(
        self,
        model_path: str,
        apply_sigmoid: bool = True,
        providers: Optional[Sequence[str]] = None,
    ) -> None:
        self.apply_sigmoid = bool(apply_sigmoid)
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_opts,
            providers=list(providers or ["CPUExecutionProvider"]),
        )
        self.input_name = self.session.get_inputs()[0].name

    def predict_tensor(self, blob_nchw: np.ndarray) -> BlurLightOutput:
        outputs = self.session.run(None, {self.input_name: blob_nchw})
        if len(outputs) == 1:
            vec = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
            probs = _sigmoid_fp32(vec) if self.apply_sigmoid else vec
            blur = float(probs[0])
            light = float(probs[1]) if probs.size > 1 else 0.5
            occ_eye = float(probs[2]) if probs.size > 2 else 0.0
            occ_mouth = float(probs[3]) if probs.size > 3 else 0.0
            return BlurLightOutput(blur=blur, light=light, occ_eye=occ_eye, occ_mouth=occ_mouth)

        # Compatibility with multi-output ONNX ([blur, light] or [blur, light, occ])
        flat = np.concatenate([np.asarray(o, dtype=np.float32).reshape(-1) for o in outputs])
        probs = _sigmoid_fp32(flat) if self.apply_sigmoid else flat
        return BlurLightOutput(
            blur=float(probs[0]),
            light=float(probs[1]) if probs.size > 1 else 0.5,
            occ_eye=float(probs[2]) if probs.size > 2 else 0.0,
            occ_mouth=float(probs[3]) if probs.size > 3 else 0.0,
        )

    def predict(self, aligned_rgb_112: np.ndarray) -> BlurLightOutput:
        return self.predict_tensor(preprocess_aligned_112(aligned_rgb_112))
