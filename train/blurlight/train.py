"""Train BlurLightNet (blur + exposure + eye/mouth occlusion) on aligned 112x112 faces.

Usage:
    python -m train.blurlight.train \
        --data-dir data/ffhq_aligned_112 \
        --save-dir checkpoints/blurlight \
        --epochs 35 --batch-size 256
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .dataset import BlurLightDataset, collect_image_paths
from .degradations import DegradationConfig
from .model import BlurLightNet, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init_fn(worker_id: int) -> None:
    """Prevent OpenCV thread oversubscription inside forked DataLoader workers & seed RNG."""
    cv2.setNumThreads(0)
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def compute_losses(
    logits: torch.Tensor,
    targets: torch.Tensor,
    smooth_l1: nn.Module,
    bce_logits: nn.Module,
    occ_weight: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    preds_reg = torch.sigmoid(logits[:, :2])
    loss_blur = smooth_l1(preds_reg[:, 0], targets[:, 0])
    loss_light = smooth_l1(preds_reg[:, 1], targets[:, 1])
    loss_occ = bce_logits(logits[:, 2:4], targets[:, 2:4])
    total = loss_blur + loss_light + occ_weight * loss_occ
    return total, {
        "total": float(total.item()),
        "blur": float(loss_blur.item()),
        "light": float(loss_light.item()),
        "occ": float(loss_occ.item()),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    smooth_l1: nn.Module,
    bce_logits: nn.Module,
    occ_weight: float,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    mae_blur = 0.0
    mae_light = 0.0
    correct_eye = 0
    correct_mouth = 0
    n_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model.forward_logits(images)
        loss, _ = compute_losses(logits, targets, smooth_l1, bce_logits, occ_weight)

        probs = torch.sigmoid(logits)
        bs = images.size(0)
        total_loss += float(loss.item()) * bs
        mae_blur += float(torch.abs(probs[:, 0] - targets[:, 0]).sum().item())
        mae_light += float(torch.abs(probs[:, 1] - targets[:, 1]).sum().item())
        correct_eye += int(((probs[:, 2] >= 0.5) == (targets[:, 2] >= 0.5)).sum().item())
        correct_mouth += int(((probs[:, 3] >= 0.5) == (targets[:, 3] >= 0.5)).sum().item())
        n_samples += bs

    denom = max(n_samples, 1)
    return {
        "val_loss": total_loss / denom,
        "mae_blur": mae_blur / denom,
        "mae_light": mae_light / denom,
        "acc_occ_eye": correct_eye / denom,
        "acc_occ_mouth": correct_mouth / denom,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BlurLightNet (blur + light + occlusion)")
    parser.add_argument("--data-dir", type=Path, required=True, help="Aligned 112x112 clean face dir")
    parser.add_argument("--save-dir", type=Path, default=Path("checkpoints/blurlight"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--occ-weight", type=float, default=0.5)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.save_dir.mkdir(parents=True, exist_ok=True)

    all_paths = collect_image_paths(args.data_dir)
    if len(all_paths) < 2:
        raise ValueError(f"Need at least 2 images to split train/val, found {len(all_paths)} in {args.data_dir}")
    rng = random.Random(args.seed)
    rng.shuffle(all_paths)
    n_val = min(len(all_paths) - 1, max(1, int(len(all_paths) * args.val_ratio)))
    val_paths = all_paths[:n_val]
    train_paths = all_paths[n_val:]

    deg_cfg = DegradationConfig()
    train_ds = BlurLightDataset(train_paths, cfg=deg_cfg, is_val=False, seed=args.seed)
    val_ds = BlurLightDataset(val_paths, cfg=deg_cfg, is_val=True, seed=args.seed + 10000)

    dl_gen = torch.Generator()
    dl_gen.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=len(train_ds) >= args.batch_size,
        worker_init_fn=_worker_init_fn if args.workers > 0 else None,
        generator=dl_gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=_worker_init_fn if args.workers > 0 else None,
    )

    model = BlurLightNet().to(device)
    print(f"Device={device} | Params={count_parameters(model):,} | Train={len(train_ds)} | Val={len(val_ds)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    smooth_l1 = nn.SmoothL1Loss(beta=0.05)
    bce_logits = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        n_seen = 0

        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model.forward_logits(images)
            loss, _ = compute_losses(logits, targets, smooth_l1, bce_logits, args.occ_weight)
            loss.backward()
            optimizer.step()

            bs = images.size(0)
            running_loss += float(loss.item()) * bs
            n_seen += bs

        scheduler.step()
        train_loss = running_loss / max(n_seen, 1)
        val_metrics = evaluate(model, val_loader, device, smooth_l1, bce_logits, args.occ_weight)
        elapsed = time.time() - t0

        record = {"epoch": epoch, "lr": scheduler.get_last_lr()[0], "train_loss": train_loss, **val_metrics}
        history.append(record)
        print(
            f"Epoch {epoch:03d}/{args.epochs} ({elapsed:.1f}s) | "
            f"train={train_loss:.4f} val={val_metrics['val_loss']:.4f} | "
            f"MAE(blur)={val_metrics['mae_blur']:.4f} MAE(light)={val_metrics['mae_light']:.4f} | "
            f"Acc(eye)={val_metrics['acc_occ_eye']:.3f} Acc(mouth)={val_metrics['acc_occ_mouth']:.3f}"
        )

        ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "val_metrics": val_metrics,
            "output_names": ["blur", "light", "occ_eye", "occ_mouth"],
        }
        torch.save(ckpt, args.save_dir / "last.pth")
        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            torch.save(ckpt, args.save_dir / "best.pth")

    (args.save_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Training complete. Best val_loss={best_val_loss:.4f}. Saved to {args.save_dir / 'best.pth'}")


if __name__ == "__main__":
    main()
