"""CLI demo for running FacePipeline on a single image, folder, or video file.

Usage:
    python tools/demo.py --config configs/loose_static.yaml --input path/to/img.jpg
    python tools/demo.py --config configs/strict_stream.yaml --video path/to/clip.mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from face_pipeline import FacePipeline  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _format_result(name: str, res) -> str:
    parts = [f"[{res.code.value}] {name}"]
    if res.pose is not None:
        parts.append(f"pose=({res.pose.roll:+.1f},{res.pose.yaw:+.1f},{res.pose.pitch:+.1f})")
    if res.quality is not None:
        q = res.quality
        parts.append(
            f"blur={q.blur:.3f} light={q.light:.3f} "
            f"occ=({q.occ_eye:.2f},{q.occ_mouth:.2f}) yy={q.yinyang:.3f} S={q.total_score:.3f}"
        )
    if res.feature_norm is not None:
        parts.append(f"norm={res.feature_norm:.2f}")
    total_ms = sum(res.timings_ms.values())
    parts.append(f"time={total_ms:.2f}ms")
    return " | ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FacePipeline demo")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/loose_static.yaml")
    parser.add_argument("--input", type=Path, help="Image file or directory")
    parser.add_argument("--video", type=str, help="Video file path or camera index (e.g. 0)")
    parser.add_argument("--no-arcface", action="store_true", help="Run Stage 1 + Stage 2 quality gate only")
    parser.add_argument("--save-aligned", type=Path, help="Optional folder to save accepted aligned_112 faces")
    args = parser.parse_args()

    pipeline = FacePipeline.from_config_file(args.config, load_arcface=not args.no_arcface)
    if args.save_aligned:
        args.save_aligned.mkdir(parents=True, exist_ok=True)

    if args.input:
        paths = [args.input] if args.input.is_file() else sorted(
            p for p in args.input.rglob("*") if p.suffix.lower() in IMAGE_EXTS
        )
        for p in paths:
            res = pipeline.process_image_file(p, extract_feature=not args.no_arcface)
            print(_format_result(p.name, res))
            if res.ok and res.aligned_112 is not None and args.save_aligned:
                cv2.imwrite(
                    str(args.save_aligned / f"{p.stem}_aligned.jpg"),
                    cv2.cvtColor(res.aligned_112, cv2.COLOR_RGB2BGR),
                )
        return

    if args.video is not None:
        src = int(args.video) if args.video.isdigit() else args.video
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {args.video}")
        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                res = pipeline.process_frame(frame, extract_feature=not args.no_arcface)
                if res.ok or frame_idx % 10 == 0:
                    print(_format_result(f"frame_{frame_idx:05d}", res))
        finally:
            cap.release()
        return

    parser.error("Please provide either --input or --video.")


if __name__ == "__main__":
    main()
