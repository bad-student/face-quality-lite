"""Offline dataset preparation: align FFHQ-256 (or custom clean faces) using YuNet.

Guarantees 100% alignment consistency between BlurLightNet training data and
runtime Stage 1 YuNet + Umeyama 112x112 preprocessing, while filtering out
extreme poses or abnormally dark/overexposed base images.

Usage:
    python -m train.blurlight.prepare_ffhq \
        --src-dir data/ffhq256 \
        --dst-dir data/ffhq_aligned_112 \
        --yunet weights/yunet_320x320.onnx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# Allow running from repository root without installing package
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from face_pipeline.detector_yunet import YuNetDetector  # noqa: E402
from face_pipeline.geometry_align import align_face_112, estimate_pose_5pt  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_clean_base_image(aligned_rgb: np.ndarray, min_luma: float, max_luma: float, min_lap_var: float) -> bool:
    """Filter out extreme dark/bright or already-blurry outliers from raw FFHQ."""
    center = aligned_rgb[24:96, 24:88]
    gray = cv2.cvtColor(center, cv2.COLOR_RGB2GRAY)
    mean_y = float(gray.mean())
    if mean_y < min_luma or mean_y > max_luma:
        return False
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return lap_var >= min_lap_var


def main() -> None:
    parser = argparse.ArgumentParser(description="Align FFHQ-256 clean faces to 112x112 with YuNet")
    parser.add_argument("--src-dir", type=Path, required=True, help="Raw FFHQ-256 image directory")
    parser.add_argument("--dst-dir", type=Path, required=True, help="Output aligned 112x112 directory")
    parser.add_argument("--yunet", type=Path, default=REPO_ROOT / "weights/yunet_320x320.onnx")
    parser.add_argument("--max-yaw", type=float, default=25.0)
    parser.add_argument("--max-pitch", type=float, default=25.0)
    parser.add_argument("--min-luma", type=float, default=55.0)
    parser.add_argument("--max-luma", type=float, default=205.0)
    parser.add_argument("--min-lap-var", type=float, default=45.0)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on processed images (0=all)")
    parser.add_argument("--jpeg-quality", type=int, default=96)
    args = parser.parse_args()

    detector = YuNetDetector(str(args.yunet), score_threshold=0.70, nms_threshold=0.40)
    args.dst_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(p for p in args.src_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if args.limit > 0:
        paths = paths[: args.limit]

    saved = 0
    skipped = 0
    for idx, img_path in enumerate(paths, start=1):
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            skipped += 1
            continue

        faces = detector.detect(bgr)
        if not faces:
            skipped += 1
            continue

        # Take largest detected face
        face = max(faces, key=lambda f: f.bbox.area)
        pose = estimate_pose_5pt(face.landmarks)
        if not pose.valid or abs(pose.yaw) > args.max_yaw or abs(pose.pitch) > args.max_pitch:
            skipped += 1
            continue

        aligned_rgb, _ = align_face_112(bgr, face.landmarks)
        if not is_clean_base_image(aligned_rgb, args.min_luma, args.max_luma, args.min_lap_var):
            skipped += 1
            continue

        rel_parts = img_path.relative_to(args.src_dir).with_suffix("").parts
        out_stem = "_".join(rel_parts)
        out_path = args.dst_dir / f"{out_stem}.jpg"
        aligned_bgr = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_path), aligned_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality])
        saved += 1

        if idx % 2000 == 0 or idx == len(paths):
            print(f"[{idx}/{len(paths)}] saved={saved}, skipped={skipped}")

    print(f"Done. Clean aligned 112x112 dataset saved to {args.dst_dir} ({saved} images).")


if __name__ == "__main__":
    main()
