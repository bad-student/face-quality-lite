"""Download FFHQ-256 images via HuggingFace (supports hf-mirror and resume).

Usage:
    HF_ENDPOINT=https://hf-mirror.com python tools/download_ffhq.py --out-dir data/ffhq256
    HF_ENDPOINT=https://hf-mirror.com python tools/download_ffhq.py --out-dir data/ffhq256 --limit 30000
"""

from __future__ import annotations

import argparse
import os
import threading
import time
from pathlib import Path


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total / (1024.0 * 1024.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download FFHQ-256 dataset to local JPG folder")
    parser.add_argument("--repo", type=str, default="merkol/ffhq-256", help="HuggingFace dataset repo")
    parser.add_argument("--out-dir", type=Path, default=Path("data/ffhq256"))
    parser.add_argument("--limit", type=int, default=0, help="Optional max images to save (0=all 70,000)")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    args = parser.parse_args()

    from datasets import load_dataset
    from datasets.utils import logging as ds_logging

    ds_logging.set_verbosity_info()
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    print(f"[Init] Loading {args.repo} via {endpoint} ...", flush=True)

    # Heartbeat thread so `tail -f` always shows live download progress even under nohup
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface")))
    repo_slug = "datasets--" + args.repo.replace("/", "--")
    hub_dir = hf_home / "hub" / repo_slug
    stop_evt = threading.Event()

    def _heartbeat() -> None:
        t0 = time.time()
        while not stop_evt.wait(10.0):
            mb = _dir_size_mb(hub_dir)
            print(f"[Fetching shards] elapsed={int(time.time() - t0)}s | cached={mb:.1f} MB", flush=True)

    hb = threading.Thread(target=_heartbeat, daemon=True)
    hb.start()
    try:
        ds = load_dataset(args.repo, split="train")
    finally:
        stop_evt.set()
        hb.join(timeout=1.0)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    total = min(len(ds), args.limit) if args.limit > 0 else len(ds)
    print(f"[Extract] Saving {total} images -> {args.out_dir}", flush=True)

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
