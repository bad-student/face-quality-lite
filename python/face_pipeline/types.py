"""Shared data structures and error codes for face_pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional

import numpy as np


class ErrorCode(str, Enum):
    OK = "OK"
    NO_FACE = "NO_FACE"
    MULTIPLE_FACES = "MULTIPLE_FACES"
    LOW_RES = "LOW_RES"
    OUT_OF_BOUND = "OUT_OF_BOUND"
    POSE_ERR = "POSE_ERR"
    BLURRY = "BLURRY"
    BAD_ILLUMINATION = "BAD_ILLUMINATION"
    OCCLUDED_EYE = "OCCLUDED_EYE"
    OCCLUDED_MOUTH = "OCCLUDED_MOUTH"
    ASYMMETRIC_LIGHT = "ASYMMETRIC_LIGHT"
    LOW_DET_SCORE = "LOW_DET_SCORE"
    LOW_QUALITY_FEATURE = "LOW_QUALITY_FEATURE"


@dataclass
class BBox:
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @property
    def width(self) -> float:
        return max(0.0, self.xmax - self.xmin)

    @property
    def height(self) -> float:
        return max(0.0, self.ymax - self.ymin)

    @property
    def area(self) -> float:
        return self.width * self.height

    def iou(self, other: "BBox") -> float:
        ix1 = max(self.xmin, other.xmin)
        iy1 = max(self.ymin, other.ymin)
        ix2 = min(self.xmax, other.xmax)
        iy2 = min(self.ymax, other.ymax)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = self.area + other.area - inter
        return inter / union if union > 1e-6 else 0.0


@dataclass
class DetectedFace:
    bbox: BBox
    score: float
    landmarks: np.ndarray  # shape (5, 2) float32: [le, re, nose, lm, rm]


@dataclass
class PoseAngles:
    roll: float
    yaw: float
    pitch: float
    yaw_ratio: float
    pitch_ratio: float
    valid: bool = True
    score: float = 0.0


@dataclass
class QualityMetrics:
    blur: float = 0.0
    light: float = 0.5
    occ_eye: float = 0.0
    occ_mouth: float = 0.0
    yinyang: float = 0.0
    cheek_median_l: float = 0.0
    cheek_median_r: float = 0.0
    skin_ratio_l: float = 1.0
    skin_ratio_r: float = 1.0
    total_score: float = 0.0


@dataclass
class FaceResult:
    ok: bool
    code: ErrorCode
    message: str = ""
    # Note: when rotation_applied != 0, face bbox/landmarks are in the rotated image frame
    # produced by rotate_image_cw(img_bgr, rotation_applied).
    face: Optional[DetectedFace] = None
    pose: Optional[PoseAngles] = None
    quality: Optional[QualityMetrics] = None
    aligned_112: Optional[np.ndarray] = None  # uint8 RGB [112, 112, 3]
    embedding: Optional[np.ndarray] = None    # float32 L2-normalized [D]
    feature_norm: Optional[float] = None      # pre-normalization ||f_raw||_2
    rotation_applied: int = 0                 # 0 / 90 / 180 / 270
    timings_ms: Dict[str, float] = field(default_factory=dict)
