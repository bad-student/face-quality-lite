"""Multi-frame video stream selector with lightweight bbox IoU tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import MultiFrameConfig
from .types import BBox, DetectedFace, PoseAngles, QualityMetrics


def compute_total_quality_score(
    pose_score: float,
    blur: float,
    light: float,
    yinyang: float,
    max_yinyang: float = 0.16,
    occ_eye: float = 0.0,
    occ_mouth: float = 0.0,
) -> float:
    """Compute composite frame selection score S_total in [0, 1]."""
    s_pose = float(np.clip(pose_score, 0.0, 1.0))
    s_blur = float(np.clip(1.0 - blur, 0.0, 1.0))
    s_light = float(np.clip(1.0 - 2.0 * abs(light - 0.5), 0.0, 1.0))
    s_yy = float(np.clip(1.0 - min(1.0, yinyang / max(max_yinyang, 1e-5)), 0.0, 1.0))
    occ_factor = float(np.clip(1.0 - 0.5 * max(occ_eye, occ_mouth), 0.5, 1.0))
    base = 0.40 * s_pose + 0.35 * s_blur + 0.15 * s_light + 0.10 * s_yy
    return float(np.clip(base * occ_factor, 0.0, 1.0))


@dataclass
class CandidateFrame:
    face: DetectedFace
    pose: PoseAngles
    quality: QualityMetrics
    aligned_112: np.ndarray
    blob_nchw: np.ndarray


class MultiFrameSelector:
    """Tracks a single active subject by bbox IoU and picks the highest-scoring frame in a window."""

    def __init__(self, cfg: MultiFrameConfig) -> None:
        self.cfg = cfg
        self._last_bbox: Optional[BBox] = None
        self._best: Optional[CandidateFrame] = None
        self._frames_in_window: int = 0
        self._miss_count: int = 0

    def reset(self) -> None:
        self._last_bbox = None
        self._best = None
        self._frames_in_window = 0
        self._miss_count = 0

    def notify_miss(self) -> Optional[CandidateFrame]:
        """Notify selector of a failed/no-face frame; flushes best if track expires."""
        if self._last_bbox is None:
            return None
        self._miss_count += 1
        if self._miss_count > self.cfg.max_miss_frames:
            winner = self._best if self._frames_in_window >= self.cfg.min_frames else None
            self.reset()
            return winner
        return None

    def update(self, candidate: CandidateFrame) -> Optional[CandidateFrame]:
        """Push a quality-passing frame; returns winning CandidateFrame when ready, else None."""
        self._miss_count = 0

        # Subject switch check via IoU
        if self._last_bbox is not None:
            if candidate.face.bbox.iou(self._last_bbox) < self.cfg.track_iou_threshold:
                self.reset()

        self._last_bbox = candidate.face.bbox
        self._frames_in_window += 1

        if self._best is None or candidate.quality.total_score > self._best.quality.total_score:
            self._best = candidate

        # Early accept if frame quality is already excellent
        if (
            self._frames_in_window >= self.cfg.min_frames
            and self._best.quality.total_score >= self.cfg.early_accept_score
        ):
            winner = self._best
            self.reset()
            return winner

        # Window completed: emit highest-scoring frame
        if self._frames_in_window >= self.cfg.window_size:
            winner = self._best
            self.reset()
            return winner

        return None
