"""Stage 3: Lightweight ArcFace / MobileFaceNet ONNX Runtime feature extractor."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort

from .quality_blurlight import preprocess_aligned_112


class ArcFaceExtractor:
    """Extract raw embedding via ONNX Runtime, compute ||f_raw||_2, and L2-normalize in FP32."""

    def __init__(
        self,
        model_path: str,
        providers: Optional[Sequence[str]] = None,
    ) -> None:
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_opts,
            providers=list(providers or ["CPUExecutionProvider"]),
        )
        self.input_name = self.session.get_inputs()[0].name

    def extract_tensor(self, blob_nchw: np.ndarray) -> Tuple[np.ndarray, float]:
        raw = np.asarray(self.session.run(None, {self.input_name: blob_nchw})[0], dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(raw))
        emb = (raw / (norm + 1e-12)).astype(np.float32)
        return emb, norm

    def extract(self, aligned_rgb_112: np.ndarray) -> Tuple[np.ndarray, float]:
        return self.extract_tensor(preprocess_aligned_112(aligned_rgb_112))
