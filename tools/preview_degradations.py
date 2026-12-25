"""Generate a visual contact sheet of BlurLightNet synthetic degradations & occlusions.

Usage:
    python3 tools/preview_degradations.py --image path/to/face.jpg --output preview_grid.jpg
    python3 tools/preview_degradations.py --image path/to/face.jpg --yunet weights/yunet_320x320.onnx --output preview_grid.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "python"))

from face_pipeline.detector_yunet import YuNetDetector, load_image_exif_bgr, select_primary_face  # noqa: E402
from face_pipeline.geometry_align import align_face_112  # noqa: E402
from train.blurlight.degradations import (  # noqa: E402
    DegradationConfig,
    apply_blur,
    apply_exposure,
    apply_eye_occlusion,
    apply_mouth_occlusion,
    apply_sensor_noise,
    synthesize_sample,
)


def _label_tile(rgb_112: np.ndarray, title: str, subtitle: str = "") -> np.ndarray:
    """Upscale 112x112 tile to 168x168 and attach a crisp dark caption bar below."""
    tile = cv2.resize(rgb_112, (168, 168), interpolation=cv2.INTER_CUBIC)
    bar = np.full((38, 168, 3), 24, dtype=np.uint8)
    cv2.putText(bar, title, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 245, 245), 1, cv2.LINE_AA)
    if subtitle:
        cv2.putText(bar, subtitle, (6, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (170, 220, 255), 1, cv2.LINE_AA)
    return np.vstack([tile, bar])


def build_preview_grid(aligned_rgb_112: np.ndarray, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tiles: List[np.ndarray] = []

    # Row 1: Clean + isolated degradations
    tiles.append(_label_tile(aligned_rgb_112, "Clean (112x112)", "blur=0.00 light=0.50"))

    eye_img = apply_eye_occlusion(aligned_rgb_112, rng)
    tiles.append(_label_tile(eye_img, "Occ: Eye/Sunglasses", "occ_eye=1.0"))

    mouth_img = apply_mouth_occlusion(aligned_rgb_112, rng)
    tiles.append(_label_tile(mouth_img, "Occ: Mask/Mouth", "occ_mouth=1.0"))

    blur_img, y_blur = apply_blur(aligned_rgb_112, rng)
    tiles.append(_label_tile(blur_img, "Blur + Noise", f"y_blur={y_blur:.2f}"))

    # Row 2: Dark / Bright / Combined random training samples
    # Force one dark and one bright sample deterministically
    dark_img, y_dark = aligned_rgb_112, 0.5
    for _ in range(20):
        cand, val = apply_exposure(aligned_rgb_112, rng)
        if val < 0.25:
            dark_img, y_dark = apply_sensor_noise(cand, rng), val
            break
    tiles.append(_label_tile(dark_img, "Under-exposed+Noise", f"y_light={y_dark:.2f}"))

    bright_img, y_bright = aligned_rgb_112, 0.5
    for _ in range(20):
        cand, val = apply_exposure(aligned_rgb_112, rng)
        if val > 0.78:
            bright_img, y_bright = cand, val
            break
    tiles.append(_label_tile(bright_img, "Over-exposed", f"y_light={y_bright:.2f}"))

    # Two full online training samples (combined degradations)
    cfg = DegradationConfig(prob_occ_eye=0.5, prob_occ_mouth=0.5, prob_blur=0.8, prob_light=0.8)
    for idx in range(1, 3):
        syn_img, t = synthesize_sample(aligned_rgb_112, rng, cfg)
        sub = f"b={t['blur']:.2f} l={t['light']:.2f} e={int(t['occ_eye'])} m={int(t['occ_mouth'])}"
        tiles.append(_label_tile(syn_img, f"Train Sample #{idx}", sub))

    row1 = np.hstack(tiles[:4])
    row2 = np.hstack(tiles[4:8])
    return np.vstack([row1, row2])


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview BlurLightNet synthetic training samples")
    parser.add_argument("--image", type=Path, required=True, help="Input face image (raw photo or 112x112 aligned)")
    parser.add_argument("--yunet", type=Path, default=None, help="Optional YuNet ONNX to align raw image first")
    parser.add_argument("--output", type=Path, default=Path("outputs/degradation_preview.jpg"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    bgr = load_image_exif_bgr(args.image)
    if args.yunet is not None and args.yunet.exists():
        det = YuNetDetector(str(args.yunet), score_threshold=0.50)
        faces = det.detect(bgr)
        primary, _ = select_primary_face(faces)
        if primary is None:
            raise RuntimeError(f"No primary face detected in {args.image}")
        aligned_rgb, _ = align_face_112(bgr, primary.landmarks)
    else:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        aligned_rgb = cv2.resize(rgb, (112, 112), interpolation=cv2.INTER_AREA)

    grid_rgb = build_preview_grid(aligned_rgb, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), cv2.cvtColor(grid_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"Saved preview contact sheet to {args.output} ({grid_rgb.shape[1]}x{grid_rgb.shape[0]})")


if __name__ == "__main__":
    main()
