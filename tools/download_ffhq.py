"""Download FFHQ-256 images via HuggingFace (supports hf-mirror and resume).

Usage:
    HF_ENDPOINT=https://hf-mirror.com python tools/download_ffhq.py --out-dir data/ffhq256
    HF_ENDPOINT=https://hf-mirror.com python tools/download_ffhq.py --out-dir data/ffhq256 --limit 30000
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download FFHQ-256 dataset to local JPG folder")
    parser.add_argument("--repo", type=str, default="merkol/ffhq-256", help="HuggingFace dataset repo")
    parser.add_argument("--out-dir", type=Path, default=Path("data/ffhq256"))
    parser.add_argument("--limit", type=int, default=0, help="Optional max images to save (0=all 70,000)")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    args = parser.parse_args()

    from datasets import load_dataset

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(args.repo, split="train")
    total = min(len(ds), args.limit) if args.limit > 0 else len(ds)
    print(f"Downloading {total} images from {args.repo} -> {args.out_dir}", flush=True)

    for idx in range(total):
        dst = args.out_dir / f"{idx:05d}.jpg"
        if dst.exists():
            continue
        img = ds[idx]["image"]
        if img.mode != "RGB":
            img = img.convert("RGB")
        img.save(dst, quality=args.jpeg_quality)
        if (idx + 1) % 5000 == 0 or (idx + 1) == total:
            print(f"[Download] {idx + 1}/{total}", flush=True)

    print(f"Download finished! Saved {total} images to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
