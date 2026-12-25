"""CLI tool for end-to-end 1:1 face verification and 1:N gallery search.

Usage:
    # 1:1 Verification
    python3 tools/demo_match.py verify --img1 a.jpg --img2 b.jpg --threshold 0.40

    # 1:N Gallery Search (registers all images in --gallery-dir using filename stem as ID)
    python3 tools/demo_match.py search --gallery-dir path/to/gallery --query path/to/query.jpg --top-k 5
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from face_pipeline import FaceGallery, FacePipeline, cosine_similarity  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def cmd_verify(args: argparse.Namespace) -> None:
    pipe = FacePipeline.from_config_file(args.config, load_arcface=True)
    r1 = pipe.process_image_file(args.img1, extract_feature=True)
    r2 = pipe.process_image_file(args.img2, extract_feature=True)

    print(f"Image 1 ({args.img1.name}): code={r1.code.value} norm={r1.feature_norm} time={sum(r1.timings_ms.values()):.2f}ms")
    print(f"Image 2 ({args.img2.name}): code={r2.code.value} norm={r2.feature_norm} time={sum(r2.timings_ms.values()):.2f}ms")

    if not (r1.ok and r2.ok and r1.embedding is not None and r2.embedding is not None):
        print("Verification aborted: one or both images failed quality gate.")
        return

    sim = cosine_similarity(r1.embedding, r2.embedding)
    same = sim >= args.threshold
    print(f"1:1 Cosine Similarity = {sim:.4f} (threshold={args.threshold:.2f}) -> {'SAME PERSON' if same else 'DIFFERENT PERSON'}")


def cmd_search(args: argparse.Namespace) -> None:
    pipe = FacePipeline.from_config_file(args.config, load_arcface=True)
    gallery = FaceGallery()

    paths = sorted(p for p in args.gallery_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    registered = 0
    rejected = 0
    for p in paths:
        res = pipe.process_image_file(p, extract_feature=True)
        if res.ok and res.embedding is not None:
            # Use parent folder name if nested (gallery/alice/1.jpg), else filename stem
            pid = p.parent.name if p.parent != args.gallery_dir else p.stem
            gallery.add(pid, res.embedding)
            registered += 1
        else:
            rejected += 1
            print(f"  [Skip gallery] {p.name}: {res.code.value} ({res.message})")

    print(f"Gallery ready: {registered} registered, {rejected} rejected by quality gate.")
    if args.save_gallery:
        gallery.save(args.save_gallery)
        print(f"Saved gallery index to {args.save_gallery}")

    q_res = pipe.process_image_file(args.query, extract_feature=True)
    print(f"Query ({args.query.name}): code={q_res.code.value} time={sum(q_res.timings_ms.values()):.2f}ms")
    if not (q_res.ok and q_res.embedding is not None):
        print(f"Query rejected: {q_res.code.value} ({q_res.message})")
        return

    t0 = time.perf_counter()
    hits = gallery.search(q_res.embedding, top_k=args.top_k, threshold=args.threshold)
    search_ms = (time.perf_counter() - t0) * 1000.0
    print(f"1:N Search ({len(gallery)} entries, {search_ms:.3f} ms):")
    for rank, h in enumerate(hits, start=1):
        status = "MATCH" if h.matched else "NO_MATCH"
        print(f"  Top-{rank}: id={h.person_id:20s} score={h.score:.4f} [{status}]")


def main() -> None:
    parser = argparse.ArgumentParser(description="1:1 verification and 1:N gallery search CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("verify", help="1:1 face verification between two images")
    p_ver.add_argument("--config", type=Path, default=REPO_ROOT / "configs/loose_static.yaml")
    p_ver.add_argument("--img1", type=Path, required=True)
    p_ver.add_argument("--img2", type=Path, required=True)
    p_ver.add_argument("--threshold", type=float, default=0.40)
    p_ver.set_defaults(func=cmd_verify)

    p_sea = sub.add_parser("search", help="1:N gallery search")
    p_sea.add_argument("--config", type=Path, default=REPO_ROOT / "configs/loose_static.yaml")
    p_sea.add_argument("--gallery-dir", type=Path, required=True)
    p_sea.add_argument("--query", type=Path, required=True)
    p_sea.add_argument("--top-k", type=int, default=5)
    p_sea.add_argument("--threshold", type=float, default=0.40)
    p_sea.add_argument("--save-gallery", type=Path, default=None)
    p_sea.set_defaults(func=cmd_search)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
