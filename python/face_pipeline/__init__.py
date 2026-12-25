"""face_pipeline: Lightweight 3-model ONNX Runtime face quality & extraction SDK."""

from .config import PipelineConfig
from .matcher import FaceGallery, MatchHit, cosine_similarity
from .pipeline import FacePipeline
from .types import (
    BBox,
    DetectedFace,
    ErrorCode,
    FaceResult,
    PoseAngles,
    QualityMetrics,
)

__all__ = [
    "BBox",
    "DetectedFace",
    "ErrorCode",
    "FaceGallery",
    "FacePipeline",
    "FaceResult",
    "MatchHit",
    "PipelineConfig",
    "PoseAngles",
    "QualityMetrics",
    "cosine_similarity",
]
