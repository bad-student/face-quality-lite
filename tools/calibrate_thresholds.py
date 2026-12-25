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
from face_pipeline.geometry_align import align_face_112, estimate_pose_5pt  # noqa: E402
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
    args = parser.parse_args()

    cfg = PipelineConfig.from_file(args.config)
    detector = YuNetDetector(cfg.models.yunet, input_size=cfg.detect.input_size, score_threshold=cfg.detect.min_score)
    blurlight = BlurLightQuality(cfg.models.blurlight, apply_sigmoid=cfg.quality.blurlight_apply_sigmoid)
    extractor = None if (args.no_arcface or not cfg.models.arcface) else ArcFaceExtractor(cfg.models.arcface)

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

    paths = sorted(p for p in args.image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    for p in paths:
        bgr = load_image_exif_bgr(p)
        faces = detector.detect(bgr)
        primary, _ = select_primary_face(faces, cfg.detect.main_face_area_ratio)
        if primary is None:
            continue
        primary = detector.refine_small_face(bgr, primary, cfg.detect.small_face_refine_px, cfg.detect.small_face_expand)
        pose = estimate_pose_5pt(primary.landmarks, pitch_zero_ratio=cfg.geometry.pitch_zero_ratio)
        aligned_112, _ = align_face_112(bgr, primary.landmarks)
        blob = preprocess_aligned_112(aligned_112)
        bl = blurlight.predict_tensor(blob)
        yy = compute_yinyang(aligned_112, eps=cfg.quality.yinyang_eps, use_skin_mask=cfg.quality.use_skin_mask)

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

    print("=== Calibration Percentile Summary ===")
    for k, v in metrics.items():
        _print_stats(k, v)


if __name__ == "__main__":
    main()
