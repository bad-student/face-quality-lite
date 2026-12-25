"""BlurLightNet: Ultra-lightweight multi-head face quality network.

Architecture:
    - Backbone: Pure 3x3 Conv + BN + ReLU downsampling 112 -> 7 (NPU/INT8 friendly)
    - Spatial aggregation: 7x7 Depthwise Conv (GDConv) to preserve spatial layout
      on aligned 112x112 faces (eyes at top-mid, mouth at bottom-mid, background on rim).
    - Heads:
        * blur_logit      -> sigmoid -> [0, 1] (0=sharp, 1=severely blurred)
        * light_logit     -> sigmoid -> [0, 1] (0=underexposed, 0.5=normal, 1=overexposed)
        * occ_eye_logit   -> sigmoid -> [0, 1] (sunglasses / eye occlusion probability)
        * occ_mouth_logit -> sigmoid -> [0, 1] (mask / mouth-nose occlusion probability)

Total parameters: ~0.223M (~890 KB FP32 / ~230 KB INT8).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
        super().__init__(
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )


class BlurLightNet(nn.Module):
    """Lightweight face quality network predicting blur, exposure, and eye/mouth occlusion."""

    def __init__(self, hidden_dim: int = 32, dropout: float = 0.0) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            ConvBNReLU(3, 16, stride=2),   # 112 -> 56
            ConvBNReLU(16, 32, stride=2),  # 56  -> 28
            ConvBNReLU(32, 32, stride=1),
            ConvBNReLU(32, 64, stride=2),  # 28  -> 14
            ConvBNReLU(64, 64, stride=1),
            ConvBNReLU(64, 96, stride=2),  # 14  -> 7
            ConvBNReLU(96, 96, stride=1),
        )
        # 7x7 GDConv preserves fixed spatial coordinates of aligned 112x112 faces
        # while adding only 96 * 49 = 4,704 parameters (<5 KB INT8).
        self.gdconv = nn.Sequential(
            nn.Conv2d(96, 96, kernel_size=7, stride=1, padding=0, groups=96, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
        )
        self.drop = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        self.head_blur = nn.Sequential(
            nn.Linear(96, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.head_light = nn.Sequential(
            nn.Linear(96, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.head_occ = nn.Sequential(
            nn.Linear(96, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2),  # [occ_eye, occ_mouth]
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape [B, 4]: [blur, light, occ_eye, occ_mouth]."""
        feat = self.backbone(x)
        feat = self.gdconv(feat).flatten(1)
        feat = self.drop(feat)
        blur_logit = self.head_blur(feat)
        light_logit = self.head_light(feat)
        occ_logits = self.head_occ(feat)
        return torch.cat([blur_logit, light_logit, occ_logits], dim=1)

    def forward(self, x: torch.Tensor, return_logits: bool = False) -> torch.Tensor:
        logits = self.forward_logits(x)
        if return_logits:
            return logits
        return torch.sigmoid(logits)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
