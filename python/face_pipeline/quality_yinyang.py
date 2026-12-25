"""Stage 2B: Asymmetric lighting (yinyang face) check on aligned 112x112 RGB image.

Improvements over raw |m_L - m_R| / 255:
    1. Relative Michelson-style contrast |m_L - m_R| / (m_L + m_R + eps), invariant to
       overall scene brightness (catches dim shadow contrast without false-rejecting bright
       gentle side lighting).
    2. Reuses Cr/Cb channels from YCrCb conversion to mask out non-skin pixels (hair strands,
       thick eyeglass rims, colored masks) inside the cheek ROIs.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Symmetric cheek ROIs on aligned 112x112 (nose axis at x = 56)
# ROI_L: x in [28, 45], y in [60, 82]
# ROI_R: x in [67, 84], y in [60, 82]
_Y_SLICE = slice(60, 83)
_XL_SLICE = slice(28, 46)
_XR_SLICE = slice(67, 85)


@dataclass
class YinYangResult:
    yinyang: float
    median_l: float
    median_r: float
    skin_ratio_l: float
    skin_ratio_r: float


def _cheek_median(roi_ycrcb: np.ndarray, use_skin_mask: bool, min_skin_ratio: float) -> tuple[float, float]:
    y_ch = roi_ycrcb[:, :, 0]
    cr_ch = roi_ycrcb[:, :, 1]
    cb_ch = roi_ycrcb[:, :, 2]

    # Mid-tone skin chroma bounds in YCrCb
    mid_skin = (cr_ch >= 130) & (cr_ch <= 178) & (cb_ch >= 75) & (cb_ch <= 132)
    # In deep shadow (Y < 45) or highlight clipping (Y > 235), chroma physically collapses
    # toward neutral (128, 128). Preserve neutral/warm extreme-luma pixels so cast shadows
    # or glare covering most of a cheek are not misclassified as non-skin and discarded.
    extreme_luma_skin = (
        ((y_ch < 45) | (y_ch > 235))
        & (cr_ch >= 126)
        & (cr_ch <= 178)
        & (cb_ch >= 75)
        & (cb_ch <= 132)
    )
    skin_mask = mid_skin | extreme_luma_skin
    skin_ratio = float(np.mean(skin_mask))

    if use_skin_mask and skin_ratio >= min_skin_ratio:
        vals = y_ch[skin_mask]
    else:
        vals = y_ch.reshape(-1)
    return float(np.median(vals)), skin_ratio


def compute_yinyang(
    aligned_rgb_112: np.ndarray,
    eps: float = 20.0,
    use_skin_mask: bool = True,
    min_skin_ratio: float = 0.35,
) -> YinYangResult:
    """Compute illumination asymmetry between symmetric cheek ROIs on aligned 112x112 RGB."""
    ycrcb = cv2.cvtColor(aligned_rgb_112, cv2.COLOR_RGB2YCrCb)
    roi_l = ycrcb[_Y_SLICE, _XL_SLICE]
    roi_r = ycrcb[_Y_SLICE, _XR_SLICE]

    med_l, skin_l = _cheek_median(roi_l, use_skin_mask=use_skin_mask, min_skin_ratio=min_skin_ratio)
    med_r, skin_r = _cheek_median(roi_r, use_skin_mask=use_skin_mask, min_skin_ratio=min_skin_ratio)

    yinyang = abs(med_l - med_r) / (med_l + med_r + float(eps))
    return YinYangResult(
        yinyang=float(yinyang),
        median_l=med_l,
        median_r=med_r,
        skin_ratio_l=skin_l,
        skin_ratio_r=skin_r,
    )
