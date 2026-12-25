"""PyTorch Dataset for online BlurLightNet training on aligned 112x112 clean faces."""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .degradations import DegradationConfig, synthesize_sample

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_image_paths(root_dir: str | Path) -> List[Path]:
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not paths:
        raise ValueError(f"No images found under: {root}")
    return paths


class BlurLightDataset(Dataset):
    """Online synthetic degradation dataset producing normalized 112x112 RGB tensors."""

    def __init__(
        self,
        image_paths: Sequence[Path],
        cfg: DegradationConfig | None = None,
        is_val: bool = False,
        seed: int = 42,
    ) -> None:
        self.image_paths = list(image_paths)
        self.cfg = cfg or DegradationConfig()
        self.is_val = is_val
        self.seed = seed

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        bgr = cv2.imread(str(self.image_paths[idx]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {self.image_paths[idx]}")
        if bgr.shape[0] != 112 or bgr.shape[1] != 112:
            bgr = cv2.resize(bgr, (112, 112), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Deterministic per-sample RNG during validation; during training derive seed
        # from PyTorch's per-worker RNG so DataLoader seeding is reproducible across workers.
        if self.is_val:
            sample_seed = self.seed + idx
        else:
            sample_seed = int(torch.randint(0, 2**63 - 1, (1,)).item())
        rng = np.random.default_rng(sample_seed)
        degraded, target_dict = synthesize_sample(rgb, rng=rng, cfg=self.cfg)

        # Shared preprocessing matching Stage 2A & Stage 3: RGB (x - 127.5) / 128.0
        tensor = (degraded.astype(np.float32) - 127.5) / 128.0
        tensor = np.transpose(tensor, (2, 0, 1))
        targets = np.array(
            [
                target_dict["blur"],
                target_dict["light"],
                target_dict["occ_eye"],
                target_dict["occ_mouth"],
            ],
            dtype=np.float32,
        )
        return torch.from_numpy(tensor), torch.from_numpy(targets)
