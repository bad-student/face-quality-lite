"""End-to-end 3-model FacePipeline orchestrating Stage 1 -> Stage 2 -> Stage 3."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np

from .config import PipelineConfig
from .detector_yunet import YuNetDetector, load_image_exif_bgr, select_primary_face
from .extractor_arcface import ArcFaceExtractor
from .geometry_align import align_face_112, check_safe_boundary, estimate_pose_5pt
from .multiframe_selector import CandidateFrame, MultiFrameSelector, compute_total_quality_score
from .quality_blurlight import BlurLightQuality, preprocess_aligned_112
from .quality_yinyang import compute_yinyang
from .types import ErrorCode, FaceResult, QualityMetrics


class FacePipeline:
    """Lightweight 3-model cascade pipeline powered by ONNX Runtime."""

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
        self.selector = MultiFrameSelector(config.multiframe)

    @classmethod
    def from_config_file(cls, config_path: str | Path, load_arcface: bool = True) -> "FacePipeline":
        return cls(PipelineConfig.from_file(config_path), load_arcface=load_arcface)

    def reset_tracker(self) -> None:
        self.selector.reset()

    def process_image_file(self, image_path: str | Path, extract_feature: bool = True) -> FaceResult:
        """Load static image with EXIF orientation applied and run single-image pipeline."""
        bgr = load_image_exif_bgr(image_path)
        return self.process_image(bgr, extract_feature=extract_feature)

    def _run_stage1_and_stage2(
        self,
        img_bgr: np.ndarray,
        allow_auto_rotate: bool,
    ) -> tuple[Optional[FaceResult], Optional[CandidateFrame], dict[str, float], int]:
        timings: dict[str, float] = {}

        # ---------------- Stage 1: YuNet detection + small-face refinement ----------------
        t0 = time.perf_counter()
        img_work, faces, rot_applied = self.detector.detect_with_auto_rotate(
            img_bgr,
            enable_auto_rotate=allow_auto_rotate,
            score_threshold=self.cfg.detect.min_score,
        )
        primary, is_multi = select_primary_face(faces, self.cfg.detect.main_face_area_ratio)
        if primary is None:
            timings["stage1_detect_ms"] = (time.perf_counter() - t0) * 1000.0
            code = ErrorCode.MULTIPLE_FACES if is_multi else ErrorCode.NO_FACE
            msg = "Multiple comparable faces detected" if is_multi else "No face detected"
            return FaceResult(ok=False, code=code, message=msg, rotation_applied=rot_applied, timings_ms=timings), None, timings, rot_applied

        primary = self.detector.refine_small_face(
            img_work,
            primary,
            small_face_px=self.cfg.detect.small_face_refine_px,
            expand_ratio=self.cfg.detect.small_face_expand,
            score_threshold=self.cfg.detect.min_score,
        )
        timings["stage1_detect_ms"] = (time.perf_counter() - t0) * 1000.0

        # ---------------- Stage 1B: Resolution, 5-pt pose & Umeyama alignment -------------
        t1 = time.perf_counter()
        if primary.bbox.width < self.cfg.detect.min_face_width or primary.bbox.height < self.cfg.detect.min_face_height:
            timings["stage1_geom_ms"] = (time.perf_counter() - t1) * 1000.0
            return (
                FaceResult(
                    ok=False,
                    code=ErrorCode.LOW_RES,
                    message=f"Face too small: {primary.bbox.width:.1f}x{primary.bbox.height:.1f}",
                    face=primary,
                    rotation_applied=rot_applied,
                    timings_ms=timings,
                ),
                None,
                timings,
                rot_applied,
            )

        pose = estimate_pose_5pt(
            primary.landmarks,
            max_roll=self.cfg.geometry.max_roll,
            max_yaw=self.cfg.geometry.max_yaw,
            max_pitch=self.cfg.geometry.max_pitch,
            pitch_zero_ratio=self.cfg.geometry.pitch_zero_ratio,
        )
        if (
            not pose.valid
            or abs(pose.roll) > self.cfg.geometry.max_roll
            or abs(pose.yaw) > self.cfg.geometry.max_yaw
            or abs(pose.pitch) > self.cfg.geometry.max_pitch
        ):
            timings["stage1_geom_ms"] = (time.perf_counter() - t1) * 1000.0
            return (
                FaceResult(
                    ok=False,
                    code=ErrorCode.POSE_ERR,
                    message=f"Pose out of range: roll={pose.roll:.1f}, yaw={pose.yaw:.1f}, pitch={pose.pitch:.1f}",
                    face=primary,
                    pose=pose,
                    rotation_applied=rot_applied,
                    timings_ms=timings,
                ),
                None,
                timings,
                rot_applied,
            )

        aligned_112, mat_2x3 = align_face_112(img_work, primary.landmarks)
        img_h, img_w = img_work.shape[:2]
        if not check_safe_boundary(mat_2x3, img_w, img_h, safe_box=self.cfg.geometry.safe_box):
            timings["stage1_geom_ms"] = (time.perf_counter() - t1) * 1000.0
            return (
                FaceResult(
                    ok=False,
                    code=ErrorCode.OUT_OF_BOUND,
                    message="Face core region clipped by image boundary",
                    face=primary,
                    pose=pose,
                    aligned_112=aligned_112,
                    rotation_applied=rot_applied,
                    timings_ms=timings,
                ),
                None,
                timings,
                rot_applied,
            )
        timings["stage1_geom_ms"] = (time.perf_counter() - t1) * 1000.0

        # ---------------- Stage 2A: BlurLightNet (blur, light, occ_eye, occ_mouth) --------
        t2 = time.perf_counter()
        blob_nchw = preprocess_aligned_112(aligned_112)
        bl_out = self.blurlight.predict_tensor(blob_nchw)
        timings["stage2a_blurlight_ms"] = (time.perf_counter() - t2) * 1000.0

        # ---------------- Stage 2B: Symmetric cheek yinyang statistics --------------------
        t3 = time.perf_counter()
        yy_out = compute_yinyang(
            aligned_112,
            eps=self.cfg.quality.yinyang_eps,
            use_skin_mask=self.cfg.quality.use_skin_mask,
            min_skin_ratio=self.cfg.quality.min_skin_ratio,
        )
        timings["stage2b_yinyang_ms"] = (time.perf_counter() - t3) * 1000.0

        total_score = compute_total_quality_score(
            pose_score=pose.score,
            blur=bl_out.blur,
            light=bl_out.light,
            yinyang=yy_out.yinyang,
            max_yinyang=self.cfg.quality.max_yinyang,
            occ_eye=bl_out.occ_eye,
            occ_mouth=bl_out.occ_mouth,
        )
        quality = QualityMetrics(
            blur=bl_out.blur,
            light=bl_out.light,
            occ_eye=bl_out.occ_eye,
            occ_mouth=bl_out.occ_mouth,
            yinyang=yy_out.yinyang,
            cheek_median_l=yy_out.median_l,
            cheek_median_r=yy_out.median_r,
            skin_ratio_l=yy_out.skin_ratio_l,
            skin_ratio_r=yy_out.skin_ratio_r,
            total_score=total_score,
        )

        # Quality gate checks (ordered by user actionability)
        qcfg = self.cfg.quality
        if bl_out.blur >= qcfg.max_blur:
            return (
                FaceResult(
                    ok=False,
                    code=ErrorCode.BLURRY,
                    message=f"Face blurry: blur={bl_out.blur:.3f} >= {qcfg.max_blur}",
                    face=primary,
                    pose=pose,
                    quality=quality,
                    aligned_112=aligned_112,
                    rotation_applied=rot_applied,
                    timings_ms=timings,
                ),
                None,
                timings,
                rot_applied,
            )

        if bl_out.light <= qcfg.min_light or bl_out.light >= qcfg.max_light:
            return (
                FaceResult(
                    ok=False,
                    code=ErrorCode.BAD_ILLUMINATION,
                    message=f"Bad illumination: light={bl_out.light:.3f} not in ({qcfg.min_light}, {qcfg.max_light})",
                    face=primary,
                    pose=pose,
                    quality=quality,
                    aligned_112=aligned_112,
                    rotation_applied=rot_applied,
                    timings_ms=timings,
                ),
                None,
                timings,
                rot_applied,
            )

        if bl_out.occ_eye >= qcfg.max_occ_eye:
            return (
                FaceResult(
                    ok=False,
                    code=ErrorCode.OCCLUDED_EYE,
                    message=f"Eye occlusion detected: occ_eye={bl_out.occ_eye:.3f} >= {qcfg.max_occ_eye}",
                    face=primary,
                    pose=pose,
                    quality=quality,
                    aligned_112=aligned_112,
                    rotation_applied=rot_applied,
                    timings_ms=timings,
                ),
                None,
                timings,
                rot_applied,
            )

        if bl_out.occ_mouth >= qcfg.max_occ_mouth:
            return (
                FaceResult(
                    ok=False,
                    code=ErrorCode.OCCLUDED_MOUTH,
                    message=f"Mouth/nose occlusion detected: occ_mouth={bl_out.occ_mouth:.3f} >= {qcfg.max_occ_mouth}",
                    face=primary,
                    pose=pose,
                    quality=quality,
                    aligned_112=aligned_112,
                    rotation_applied=rot_applied,
                    timings_ms=timings,
                ),
                None,
                timings,
                rot_applied,
            )

        if yy_out.yinyang >= qcfg.max_yinyang:
            return (
                FaceResult(
                    ok=False,
                    code=ErrorCode.ASYMMETRIC_LIGHT,
                    message=f"Asymmetric cheek lighting: yinyang={yy_out.yinyang:.3f} >= {qcfg.max_yinyang}",
                    face=primary,
                    pose=pose,
                    quality=quality,
                    aligned_112=aligned_112,
                    rotation_applied=rot_applied,
                    timings_ms=timings,
                ),
                None,
                timings,
                rot_applied,
            )

        # Dual-tier detection confidence check (after quality diagnostics!)
        if primary.score < self.cfg.detect.high_score:
            return (
                FaceResult(
                    ok=False,
                    code=ErrorCode.LOW_DET_SCORE,
                    message=f"Low detection confidence: score={primary.score:.3f} < {self.cfg.detect.high_score}",
                    face=primary,
                    pose=pose,
                    quality=quality,
                    aligned_112=aligned_112,
                    rotation_applied=rot_applied,
                    timings_ms=timings,
                ),
                None,
                timings,
                rot_applied,
            )

        candidate = CandidateFrame(
            face=primary,
            pose=pose,
            quality=quality,
            aligned_112=aligned_112,
            blob_nchw=blob_nchw,
        )
        return None, candidate, timings, rot_applied

    def _run_stage3(
        self,
        candidate: CandidateFrame,
        timings: dict[str, float],
        rot_applied: int,
        extract_feature: bool,
    ) -> FaceResult:
        embedding: Optional[np.ndarray] = None
        feat_norm: Optional[float] = None

        if extract_feature and self.extractor is not None:
            t4 = time.perf_counter()
            embedding, feat_norm = self.extractor.extract_tensor(candidate.blob_nchw)
            timings["stage3_arcface_ms"] = (time.perf_counter() - t4) * 1000.0

            if self.cfg.feature.min_feature_norm > 0.0 and feat_norm < self.cfg.feature.min_feature_norm:
                return FaceResult(
                    ok=False,
                    code=ErrorCode.LOW_QUALITY_FEATURE,
                    message=f"Feature norm below threshold: {feat_norm:.3f} < {self.cfg.feature.min_feature_norm}",
                    face=candidate.face,
                    pose=candidate.pose,
                    quality=candidate.quality,
                    aligned_112=candidate.aligned_112,
                    embedding=None,
                    feature_norm=feat_norm,
                    rotation_applied=rot_applied,
                    timings_ms=timings,
                )

        return FaceResult(
            ok=True,
            code=ErrorCode.OK,
            message="OK",
            face=candidate.face,
            pose=candidate.pose,
            quality=candidate.quality,
            aligned_112=candidate.aligned_112,
            embedding=embedding,
            feature_norm=feat_norm,
            rotation_applied=rot_applied,
            timings_ms=timings,
        )

    def process_image(self, img_bgr: np.ndarray, extract_feature: bool = True) -> FaceResult:
        """Process a single static image (no multi-frame buffering)."""
        early_err, candidate, timings, rot_applied = self._run_stage1_and_stage2(
            img_bgr,
            allow_auto_rotate=self.cfg.detect.enable_auto_rotate,
        )
        if early_err is not None or candidate is None:
            return early_err  # type: ignore[return-value]
        return self._run_stage3(candidate, timings, rot_applied, extract_feature=extract_feature)

    def process_frame(self, frame_bgr: np.ndarray, extract_feature: bool = True) -> FaceResult:
        """Process one frame from a video stream (uses MultiFrameSelector when enabled)."""
        if not self.cfg.multiframe.enabled:
            return self.process_image(frame_bgr, extract_feature=extract_feature)

        early_err, candidate, timings, rot_applied = self._run_stage1_and_stage2(
            frame_bgr,
            allow_auto_rotate=False,
        )
        if early_err is not None or candidate is None:
            flushed = self.selector.notify_miss()
            if flushed is not None:
                return self._run_stage3(flushed, timings, 0, extract_feature=extract_feature)
            return early_err  # type: ignore[return-value]

        winner = self.selector.update(candidate)
        if winner is None:
            return FaceResult(
                ok=False,
                code=ErrorCode.PENDING_MULTI_FRAME,
                message="Frame buffered for multi-frame quality selection",
                face=candidate.face,
                pose=candidate.pose,
                quality=candidate.quality,
                aligned_112=candidate.aligned_112,
                rotation_applied=rot_applied,
                timings_ms=timings,
            )
        return self._run_stage3(winner, timings, rot_applied, extract_feature=extract_feature)
