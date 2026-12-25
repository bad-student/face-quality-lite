"""Stage-by-stage latency benchmark for FacePipeline on ONNX Runtime.

Usage:
    python tools/benchmark.py --config configs/loose_static.yaml --image path/to/face.jpg --iters 100
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from face_pipeline import FacePipeline  # noqa: E402
from face_pipeline.detector_yunet import load_image_exif_bgr  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark per-stage latency of FacePipeline")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/loose_static.yaml")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--no-arcface", action="store_true")
    args = parser.parse_args()

    pipeline = FacePipeline.from_config_file(args.config, load_arcface=not args.no_arcface)
    bgr = load_image_exif_bgr(args.image)

    for _ in range(args.warmup):
        pipeline.process_image(bgr, extract_feature=not args.no_arcface)

    buckets: dict[str, list[float]] = defaultdict(list)
    last_code = None
    for _ in range(args.iters):
        res = pipeline.process_image(bgr, extract_feature=not args.no_arcface)
        last_code = res.code.value
        total = 0.0
        for k, v in res.timings_ms.items():
            buckets[k].append(v)
            total += v
        buckets["total_ms"].append(total)

    print(f"Benchmark ({args.iters} iters) | last_code={last_code}")
    for k, vals in buckets.items():
        arr = np.asarray(vals, dtype=np.float64)
        print(f"  {k:22s}: mean={arr.mean():6.2f} ms | p50={np.percentile(arr, 50):6.2f} ms | p95={np.percentile(arr, 95):6.2f} ms")


if __name__ == "__main__":
    main()
