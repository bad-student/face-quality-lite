"""Calibrate Stage 2 & Stage 3 thresholds on 200~300 real business camera images.

Runs YuNet -> Alignment -> BlurLightNet -> Yinyang -> ArcFace WITHOUT early exit
on Stage 2/3, then prints percentile distributions so you can set exact YAML thresholds.

Usage:
    python tools/calibrate_thresholds.py \
        --config configs/strict_stream.yaml \
        --image-dir path/to/real_camera_samples
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from face_pipeline.config import PipelineConfig  # noqa: E402
from face_pipeline.detector_yunet import YuNetDetector, load_image_exif_bgr, select_primary_face  # noqa: E402
from face_pipeline.extractor_arcface import ArcFaceExtractor  # noqa: E402
from face_pipeline.geometry_align import align_face_112, check_safe_boundary, estimate_pose_5pt  # noqa: E402
from face_pipeline.quality_blurlight import BlurLightQuality, preprocess_aligned_112  # noqa: E402
from face_pipeline.quality_yinyang import compute_yinyang  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _print_stats(name: str, values: List[float]) -> None:
    if not values:
        print(f"{name:14s}: (no samples)")
        return
    arr = np.asarray(values, dtype=np.float64)
    p5, p10, p50, p90, p95 = np.percentile(arr, [5, 10, 50, 90, 95])
    print(
        f"{name:14s}: n={len(arr):4d} | mean={arr.mean():.3f} | "
        f"p5={p5:.3f} p10={p10:.3f} p50={p50:.3f} p90={p90:.3f} p95={p95:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate FacePipeline thresholds on real images")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/strict_stream.yaml")
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--no-arcface", action="store_true")
    parser.add_argument(
        "--include-invalid-geom",
        action="store_true",
        help="Include LOW_RES / POSE_ERR / OUT_OF_BOUND faces in Stage 2/3 statistics (not recommended)",
    )
    args = parser.parse_args()

    cfg = PipelineConfig.from_file(args.config)
    providers = cfg.models.providers
    detector = YuNetDetector(
        cfg.models.yunet,
        input_size=cfg.detect.input_size,
        score_threshold=cfg.detect.min_score,
        nms_threshold=cfg.detect.nms_threshold,
        providers=providers,
    )
    blurlight = BlurLightQuality(
        cfg.models.blurlight,
        apply_sigmoid=cfg.quality.blurlight_apply_sigmoid,
        providers=providers,
    )
    extractor = (
        None
        if (args.no_arcface or not cfg.models.arcface)
        else ArcFaceExtractor(cfg.models.arcface, providers=providers)
    )

    metrics: Dict[str, List[float]] = {
        "det_score": [],
        "abs_yaw": [],
        "abs_pitch": [],
        "pitch_ratio": [],
        "blur": [],
        "light": [],
        "occ_eye": [],
        "occ_mouth": [],
        "yinyang": [],
        "feature_norm": [],
    }
    skipped: Dict[str, int] = {"no_or_multi_face": 0, "low_res": 0, "pose_err": 0, "out_of_bound": 0}

    paths = sorted(p for p in args.image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    for p in paths:
        bgr = load_image_exif_bgr(p)
        img_work, faces, _ = detector.detect_with_auto_rotate(
            bgr,
            enable_auto_rotate=cfg.detect.enable_auto_rotate,
            score_threshold=cfg.detect.min_score,
            high_score_threshold=cfg.detect.high_score,
        )
        primary, _ = select_primary_face(faces, cfg.detect.main_face_area_ratio)
        if primary is None:
            skipped["no_or_multi_face"] += 1
            continue
        primary = detector.refine_small_face(
            img_work,
            primary,
            cfg.detect.small_face_refine_px,
            cfg.detect.small_face_expand,
            score_threshold=cfg.detect.min_score,
        )

        pose = estimate_pose_5pt(
            primary.landmarks,
            max_roll=cfg.geometry.max_roll,
            max_yaw=cfg.geometry.max_yaw,
            max_pitch=cfg.geometry.max_pitch,
            pitch_zero_ratio=cfg.geometry.pitch_zero_ratio,
        )
        aligned_112, mat_2x3 = align_face_112(img_work, primary.landmarks)
        img_h, img_w = img_work.shape[:2]

        if not args.include_invalid_geom:
            if (
                primary.bbox.width < cfg.detect.min_face_width
                or primary.bbox.height < cfg.detect.min_face_height
            ):
                skipped["low_res"] += 1
                continue
            if (
                not pose.valid
                or abs(pose.roll) > cfg.geometry.max_roll
                or abs(pose.yaw) > cfg.geometry.max_yaw
                or abs(pose.pitch) > cfg.geometry.max_pitch
            ):
                skipped["pose_err"] += 1
                continue
            if not check_safe_boundary(mat_2x3, img_w, img_h, safe_box=cfg.geometry.safe_box):
                skipped["out_of_bound"] += 1
                continue

        blob = preprocess_aligned_112(aligned_112)
        bl = blurlight.predict_tensor(blob)
        yy = compute_yinyang(
            aligned_112,
            eps=cfg.quality.yinyang_eps,
            use_skin_mask=cfg.quality.use_skin_mask,
            min_skin_ratio=cfg.quality.min_skin_ratio,
        )

        metrics["det_score"].append(primary.score)
        metrics["abs_yaw"].append(abs(pose.yaw))
        metrics["abs_pitch"].append(abs(pose.pitch))
        metrics["pitch_ratio"].append(pose.pitch_ratio)
        metrics["blur"].append(bl.blur)
        metrics["light"].append(bl.light)
        metrics["occ_eye"].append(bl.occ_eye)
        metrics["occ_mouth"].append(bl.occ_mouth)
        metrics["yinyang"].append(yy.yinyang)

        if extractor is not None:
            _, norm = extractor.extract_tensor(blob)
            metrics["feature_norm"].append(norm)

    print(f"=== Calibration Percentile Summary (total={len(paths)}, skipped={skipped}) ===")
    for k, v in metrics.items():
        _print_stats(k, v)


if __name__ == "__main__":
    main()
