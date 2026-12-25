"""Non-early-exiting FaceScorer mirroring FacePipeline hard gates for evaluation."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from face_pipeline.config import PipelineConfig  # noqa: E402
from face_pipeline.detector_yunet import (  # noqa: E402
    YuNetDetector,
    load_image_exif_bgr,
    select_primary_face,
)
from face_pipeline.extractor_arcface import ArcFaceExtractor  # noqa: E402
from face_pipeline.geometry_align import (  # noqa: E402
    align_face_112,
    check_safe_boundary,
    estimate_pose_5pt,
)
from face_pipeline.pipeline import compute_total_quality_score  # noqa: E402
from face_pipeline.quality_blurlight import (  # noqa: E402
    BlurLightQuality,
    preprocess_aligned_112,
)
from face_pipeline.quality_yinyang import compute_yinyang  # noqa: E402
from face_pipeline.types import DetectedFace, ErrorCode, PoseAngles  # noqa: E402


@dataclass
class ScoreRecord:
    """Complete Stage 1 + Stage 2 + Stage 3 telemetry without early gate exit."""

    detected: bool
    pipeline_code: ErrorCode      # Exact ErrorCode FacePipeline.process_image would return
    geom_code: ErrorCode          # OK, NO_FACE, MULTIPLE_FACES, LOW_RES, POSE_ERR, OUT_OF_BOUND
    quality_code: ErrorCode       # Stage 2 quality-only gate: OK, BLURRY, BAD_ILLUMINATION, OCC_*, ASYMMETRIC_LIGHT
    det_score: float = float("nan")
    face_width: float = float("nan")
    face_height: float = float("nan")
    iod: float = float("nan")
    roll: float = float("nan")
    yaw: float = float("nan")
    pitch: float = float("nan")
    pose_score: float = float("nan")
    blur: float = float("nan")
    light: float = float("nan")
    occ_eye: float = float("nan")
    occ_mouth: float = float("nan")
    yinyang: float = float("nan")
    total_score: float = float("nan")
    feature_norm: float = float("nan")
    rotation_applied: int = 0                    # 0 / 90 / 180 / 270 CW applied by auto-rotate
    pose_valid: bool = True
    in_safe_bound: bool = True
    used_prealigned: bool = False
    landmarks: Optional[np.ndarray] = None       # (5, 2) float32 in working (rotated) image frame
    aligned_rgb_112: Optional[np.ndarray] = None
    embedding: Optional[np.ndarray] = None
    source_path: str = ""

    @property
    def pipeline_ok(self) -> bool:
        return self.pipeline_code == ErrorCode.OK

    @property
    def quality_ok(self) -> bool:
        """True if face was detected and passed all Stage 2 quality gates (ignoring resolution/pose)."""
        return self.detected and self.quality_code == ErrorCode.OK


class FaceScorer:
    """Runs all pipeline stages to completion while reproducing exact pipeline ErrorCodes."""

    def __init__(self, config: PipelineConfig, load_arcface: bool = True) -> None:
        self.cfg = config
        providers = config.models.providers

        self.detector = YuNetDetector(
            model_path=config.models.yunet,
            input_size=config.detect.input_size,
            score_threshold=config.detect.min_score,
            nms_threshold=config.detect.nms_threshold,
            providers=providers,
        )
        self.blurlight = BlurLightQuality(
            model_path=config.models.blurlight,
            apply_sigmoid=config.quality.blurlight_apply_sigmoid,
            providers=providers,
        )
        self.extractor: Optional[ArcFaceExtractor] = None
        if load_arcface and config.models.arcface:
            self.extractor = ArcFaceExtractor(
                model_path=config.models.arcface,
                providers=providers,
            )

    @classmethod
    def from_config_file(cls, config_path: str | Path, load_arcface: bool = True) -> "FaceScorer":
        return cls(PipelineConfig.from_file(config_path), load_arcface=load_arcface)

    def _eval_quality_code(
        self,
        blur: float,
        light: float,
        occ_eye: float,
        occ_mouth: float,
        yinyang: float,
    ) -> ErrorCode:
        qcfg = self.cfg.quality
        if blur > qcfg.max_blur:
            return ErrorCode.BLURRY
        if light < qcfg.min_light or light > qcfg.max_light:
            return ErrorCode.BAD_ILLUMINATION
        if occ_eye > qcfg.max_occ_eye:
            return ErrorCode.OCCLUDED_EYE
        if occ_mouth > qcfg.max_occ_mouth:
            return ErrorCode.OCCLUDED_MOUTH
        if yinyang > qcfg.max_yinyang:
            return ErrorCode.ASYMMETRIC_LIGHT
        return ErrorCode.OK

    def score_aligned_112(
        self,
        aligned_rgb_112: np.ndarray,
        pose_score: float = 1.0,
        keep_image: bool = False,
        keep_embedding: bool = True,
        extract_feature: bool = True,
        source_path: str = "",
    ) -> ScoreRecord:
        """Score an already-aligned 112x112 RGB face (e.g. xqlfw_aligned_112)."""
        if aligned_rgb_112.shape[:2] != (112, 112):
            aligned_rgb_112 = cv2.resize(aligned_rgb_112, (112, 112), interpolation=cv2.INTER_AREA)

        blob = preprocess_aligned_112(aligned_rgb_112)
        bl_out = self.blurlight.predict_tensor(blob)
        yy_out = compute_yinyang(
            aligned_rgb_112,
            eps=self.cfg.quality.yinyang_eps,
            use_skin_mask=self.cfg.quality.use_skin_mask,
            min_skin_ratio=self.cfg.quality.min_skin_ratio,
        )
        total_score = compute_total_quality_score(
            pose_score=pose_score,
            blur=bl_out.blur,
            light=bl_out.light,
            yinyang=yy_out.yinyang,
            max_yinyang=self.cfg.quality.max_yinyang,
            occ_eye=bl_out.occ_eye,
            occ_mouth=bl_out.occ_mouth,
        )
        quality_code = self._eval_quality_code(
            blur=bl_out.blur,
            light=bl_out.light,
            occ_eye=bl_out.occ_eye,
            occ_mouth=bl_out.occ_mouth,
            yinyang=yy_out.yinyang,
        )

        emb: Optional[np.ndarray] = None
        feat_norm = float("nan")
        pipeline_code = quality_code
        if extract_feature and self.extractor is not None:
            raw_emb, feat_norm = self.extractor.extract_tensor(blob)
            if keep_embedding:
                emb = raw_emb
            if (
                pipeline_code == ErrorCode.OK
                and self.cfg.feature.min_feature_norm > 0.0
                and feat_norm < self.cfg.feature.min_feature_norm
            ):
                pipeline_code = ErrorCode.LOW_QUALITY_FEATURE

        return ScoreRecord(
            detected=True,
            pipeline_code=pipeline_code,
            geom_code=ErrorCode.OK,
            quality_code=quality_code,
            det_score=1.0,
            face_width=112.0,
            face_height=112.0,
            iod=35.24,
            roll=0.0,
            yaw=0.0,
            pitch=0.0,
            pose_score=pose_score,
            blur=bl_out.blur,
            light=bl_out.light,
            occ_eye=bl_out.occ_eye,
            occ_mouth=bl_out.occ_mouth,
            yinyang=yy_out.yinyang,
            total_score=total_score,
            feature_norm=feat_norm,
            rotation_applied=0,
            pose_valid=True,
            in_safe_bound=True,
            used_prealigned=True,
            aligned_rgb_112=aligned_rgb_112.copy() if keep_image else None,
            embedding=emb,
            source_path=source_path,
        )

    def score_image(
        self,
        img_bgr: np.ndarray,
        frozen_landmarks: Optional[np.ndarray] = None,
        keep_image: bool = False,
        keep_embedding: bool = True,
        extract_feature: bool = True,
        source_path: str = "",
    ) -> ScoreRecord:
        """Run full Stage 1 -> Stage 2 -> Stage 3 without early exit on quality/geometry."""
        primary: Optional[DetectedFace] = None
        img_work = img_bgr
        rot_applied = 0
        in_safe_bound = True

        if frozen_landmarks is not None:
            lm = np.asarray(frozen_landmarks, dtype=np.float32)
            det_score = 1.0
            iod = float(np.linalg.norm(lm[1] - lm[0]))
            face_w = iod * 2.6
            face_h = iod * 3.1
            geom_code = ErrorCode.OK
            pose: PoseAngles = estimate_pose_5pt(
                lm,
                max_roll=self.cfg.geometry.max_roll,
                max_yaw=self.cfg.geometry.max_yaw,
                max_pitch=self.cfg.geometry.max_pitch,
                pitch_zero_ratio=self.cfg.geometry.pitch_zero_ratio,
            )
            aligned_112, _ = align_face_112(img_work, lm)
        else:
            img_work, faces, rot_applied = self.detector.detect_with_auto_rotate(
                img_bgr,
                enable_auto_rotate=self.cfg.detect.enable_auto_rotate,
                score_threshold=self.cfg.detect.min_score,
                high_score_threshold=self.cfg.detect.high_score,
            )
            primary, is_multi = select_primary_face(faces, self.cfg.detect.main_face_area_ratio)
            if primary is None:
                code = ErrorCode.MULTIPLE_FACES if is_multi else ErrorCode.NO_FACE
                return ScoreRecord(
                    detected=False,
                    pipeline_code=code,
                    geom_code=code,
                    quality_code=code,
                    rotation_applied=rot_applied,
                    pose_valid=False,
                    in_safe_bound=False,
                    used_prealigned=False,
                    source_path=source_path,
                )

            primary = self.detector.refine_small_face(
                img_work,
                primary,
                small_face_px=self.cfg.detect.small_face_refine_px,
                expand_ratio=self.cfg.detect.small_face_expand,
                score_threshold=self.cfg.detect.min_score,
            )
            lm = primary.landmarks
            det_score = primary.score
            face_w = primary.bbox.width
            face_h = primary.bbox.height
            iod = float(np.linalg.norm(lm[1] - lm[0]))

            pose = estimate_pose_5pt(
                lm,
                max_roll=self.cfg.geometry.max_roll,
                max_yaw=self.cfg.geometry.max_yaw,
                max_pitch=self.cfg.geometry.max_pitch,
                pitch_zero_ratio=self.cfg.geometry.pitch_zero_ratio,
            )
            aligned_112, mat_2x3 = align_face_112(img_work, lm)
            img_h, img_w = img_work.shape[:2]
            in_safe_bound = check_safe_boundary(mat_2x3, img_w, img_h, safe_box=self.cfg.geometry.safe_box)

            # Record first failing geometry check in exact FacePipeline order
            geom_code = ErrorCode.OK
            if face_w < self.cfg.detect.min_face_width or face_h < self.cfg.detect.min_face_height:
                geom_code = ErrorCode.LOW_RES
            elif (
                not pose.valid
                or abs(pose.roll) > self.cfg.geometry.max_roll
                or abs(pose.yaw) > self.cfg.geometry.max_yaw
                or abs(pose.pitch) > self.cfg.geometry.max_pitch
            ):
                geom_code = ErrorCode.POSE_ERR
            elif not in_safe_bound:
                geom_code = ErrorCode.OUT_OF_BOUND

        # Always run Stage 2A & 2B so quality scores are observable regardless of geom_code
        blob = preprocess_aligned_112(aligned_112)
        bl_out = self.blurlight.predict_tensor(blob)
        yy_out = compute_yinyang(
            aligned_112,
            eps=self.cfg.quality.yinyang_eps,
            use_skin_mask=self.cfg.quality.use_skin_mask,
            min_skin_ratio=self.cfg.quality.min_skin_ratio,
        )
        total_score = compute_total_quality_score(
            pose_score=pose.score,
            blur=bl_out.blur,
            light=bl_out.light,
            yinyang=yy_out.yinyang,
            max_yinyang=self.cfg.quality.max_yinyang,
            occ_eye=bl_out.occ_eye,
            occ_mouth=bl_out.occ_mouth,
        )
        quality_code = self._eval_quality_code(
            blur=bl_out.blur,
            light=bl_out.light,
            occ_eye=bl_out.occ_eye,
            occ_mouth=bl_out.occ_mouth,
            yinyang=yy_out.yinyang,
        )

        emb: Optional[np.ndarray] = None
        feat_norm = float("nan")
        if extract_feature and self.extractor is not None:
            raw_emb, feat_norm = self.extractor.extract_tensor(blob)
            if keep_embedding:
                emb = raw_emb

        # Reconstruct exact FacePipeline cascade priority
        if geom_code != ErrorCode.OK:
            pipeline_code = geom_code
        elif quality_code != ErrorCode.OK:
            pipeline_code = quality_code
        elif frozen_landmarks is None and det_score < self.cfg.detect.high_score:
            pipeline_code = ErrorCode.LOW_DET_SCORE
        elif (
            extract_feature
            and self.extractor is not None
            and self.cfg.feature.min_feature_norm > 0.0
            and feat_norm < self.cfg.feature.min_feature_norm
        ):
            pipeline_code = ErrorCode.LOW_QUALITY_FEATURE
        else:
            pipeline_code = ErrorCode.OK

        return ScoreRecord(
            detected=True,
            pipeline_code=pipeline_code,
            geom_code=geom_code,
            quality_code=quality_code,
            det_score=det_score,
            face_width=face_w,
            face_height=face_h,
            iod=iod,
            roll=pose.roll,
            yaw=pose.yaw,
            pitch=pose.pitch,
            pose_score=pose.score,
            blur=bl_out.blur,
            light=bl_out.light,
            occ_eye=bl_out.occ_eye,
            occ_mouth=bl_out.occ_mouth,
            yinyang=yy_out.yinyang,
            total_score=total_score,
            feature_norm=feat_norm,
            rotation_applied=rot_applied,
            pose_valid=pose.valid,
            in_safe_bound=in_safe_bound,
            used_prealigned=False,
            landmarks=lm.copy(),
            aligned_rgb_112=aligned_112.copy() if keep_image else None,
            embedding=emb,
            source_path=source_path,
        )

    def score_file(
        self,
        image_path: str | Path,
        prealigned_112: str = "auto",
        keep_image: bool = False,
        keep_embedding: bool = True,
        extract_feature: bool = True,
    ) -> ScoreRecord:
        """Score an image file. prealigned_112 in {'auto', 'yes', 'no'}."""
        p = Path(image_path)
        bgr = load_image_exif_bgr(p)
        use_prealigned = prealigned_112 == "yes" or (
            prealigned_112 == "auto" and bgr.shape[0] == 112 and bgr.shape[1] == 112
        )
        if use_prealigned:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return self.score_aligned_112(
                rgb,
                keep_image=keep_image,
                keep_embedding=keep_embedding,
                extract_feature=extract_feature,
                source_path=str(p),
            )
        return self.score_image(
            bgr,
            keep_image=keep_image,
            keep_embedding=keep_embedding,
            extract_feature=extract_feature,
            source_path=str(p),
        )
