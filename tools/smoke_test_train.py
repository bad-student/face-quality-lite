"""End-to-end training smoke test (prepare -> train -> export_onnx -> FacePipeline).

Runs inside an auto-cleaned temporary directory in ~15 seconds on GPU without
touching data/, checkpoints/, or weights/blurlight_112x112.onnx.

Usage:
    python tools/smoke_test_train.py
    python tools/smoke_test_train.py --yunet weights/yunet_320x320.onnx --samples 64
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))


def _run_step(title: str, cmd: list[str]) -> None:
    print(f"\n--- {title} ---", flush=True)
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="15-second end-to-end BlurLightNet training smoke test")
    parser.add_argument("--yunet", type=Path, default=REPO_ROOT / "weights/yunet_320x320.onnx")
    parser.add_argument("--sample-image", type=Path, default=REPO_ROOT / "tests/fixtures/sample_face.jpg")
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    if not args.yunet.exists():
        raise FileNotFoundError(f"YuNet ONNX not found: {args.yunet}")
    if not args.sample_image.exists():
        raise FileNotFoundError(f"Sample face image not found: {args.sample_image}")

    py = sys.executable
    with tempfile.TemporaryDirectory(prefix="blurlight_smoke_") as tmp_str:
        tmp = Path(tmp_str)
        raw_dir = tmp / "raw"
        aligned_dir = tmp / "aligned"
        ckpt_dir = tmp / "ckpt"
        onnx_path = tmp / "blurlight_smoke.onnx"
        raw_dir.mkdir(parents=True, exist_ok=True)

        # 1. Seed temporary raw folder with sample face copies
        for i in range(args.samples):
            shutil.copy2(args.sample_image, raw_dir / f"face_{i:03d}.jpg")

        # 2. Stage 1 offline YuNet alignment
        _run_step(
            "[1/4] YuNet offline alignment (prepare_ffhq.py)",
            [
                py, "-m", "train.blurlight.prepare_ffhq",
                "--src-dir", str(raw_dir),
                "--dst-dir", str(aligned_dir),
                "--yunet", str(args.yunet),
            ],
        )

        # 3. PyTorch GPU/CPU short training
        _run_step(
            f"[2/4] BlurLightNet training ({args.epochs} epochs)",
            [
                py, "-m", "train.blurlight.train",
                "--data-dir", str(aligned_dir),
                "--save-dir", str(ckpt_dir),
                "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size),
                "--workers", str(args.workers),
            ],
        )

        # 4. Static ONNX export + PyTorch vs ORT parity check
        _run_step(
            "[3/4] Static ONNX export & ORT parity check",
            [
                py, "-m", "train.blurlight.export_onnx",
                "--ckpt", str(ckpt_dir / "best.pth"),
                "--output", str(onnx_path),
            ],
        )

        # 5. Load exported ONNX in FacePipeline
        print("\n--- [4/4] FacePipeline ONNX Runtime verification ---", flush=True)
        from face_pipeline import FacePipeline, PipelineConfig

        cfg = PipelineConfig.from_file(REPO_ROOT / "configs/loose_static.yaml")
        cfg.models.yunet = str(args.yunet)
        cfg.models.blurlight = str(onnx_path)
        pipe = FacePipeline(cfg, load_arcface=False)
        bgr = cv2.imread(str(args.sample_image), cv2.IMREAD_COLOR)
        res = pipe.process_image(bgr, extract_feature=False)
        assert res.quality is not None, f"Pipeline failed before Stage 2: {res.code.value} ({res.message})"
        q = res.quality
        print(
            f"Pipeline ran cleanly -> code={res.code.value} | "
            f"blur={q.blur:.3f} light={q.light:.3f} occ=({q.occ_eye:.2f},{q.occ_mouth:.2f}) yy={q.yinyang:.3f}"
        )

    print("\n[PASS] Full training -> export -> ONNX Runtime smoke test succeeded!")


if __name__ == "__main__":
    main()
