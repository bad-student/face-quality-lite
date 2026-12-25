"""Held-out full-image physical degradation engine (independent from train/blurlight/degradations.py).

Key differences from training synthesis:
    1. Applied in ORIGINAL full-image space (scaled by inter-ocular distance IOD), prior to YuNet
       detection and Umeyama alignment.
    2. Defocus uses an optical circular disk (pillbox) PSF rather than a Gaussian kernel.
    3. Camera shake uses a curved inertial random-walk trajectory PSF rather than a straight line.
    4. Low-light & overexposure operate in linearized sRGB light space with Poisson-Gaussian sensor
       noise, partial auto-exposure gain, bilateral ISP smearing, and hard sensor saturation clipping.
    5. Side-lighting applies a continuous linear-light gradient oriented along the eye axis.
    6. Eye & mouth occlusions rotate with the face and include same-subject skin-textured hand
       occlusions sampled from the cheek/forehead in addition to sunglasses and face masks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple

import cv2
import numpy as np


_SRGB_TO_LIN_LUT = np.power(np.arange(256, dtype=np.float32) / 255.0, 2.2)
_LIN_LUT_SIZE = 4096
_LIN_TO_SRGB_LUT = np.clip(
    np.round(np.power(np.linspace(0.0, 1.0, _LIN_LUT_SIZE, dtype=np.float32), 1.0 / 2.2) * 255.0),
    0,
    255,
).astype(np.uint8)


def _srgb_to_linear(img_u8: np.ndarray) -> np.ndarray:
    return _SRGB_TO_LIN_LUT[img_u8]


def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    idx = np.clip(np.rint(lin * (_LIN_LUT_SIZE - 1)).astype(np.int32), 0, _LIN_LUT_SIZE - 1)
    return _LIN_TO_SRGB_LUT[idx]


def _eye_frame(landmarks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (eye_mid, u_right, n_down, iod) in original image coordinates."""
    lm = np.asarray(landmarks, dtype=np.float32)
    le, re = lm[0], lm[1]
    vec = re - le
    iod = float(max(np.linalg.norm(vec), 12.0))
    u = vec / iod
    # Ensure n_down points toward mouth
    n_down = np.array([-u[1], u[0]], dtype=np.float32)
    mouth_mid = 0.5 * (lm[3] + lm[4])
    eye_mid = 0.5 * (le + re)
    if float(np.dot(mouth_mid - eye_mid, n_down)) < 0.0:
        n_down = -n_down
    return eye_mid, u, n_down, iod


# ---------------------------------------------------------------------------
# Benign negative controls (should NOT trigger false quality rejections)
# ---------------------------------------------------------------------------


def apply_benign_sensor_noise(
    img_bgr: np.ndarray,
    landmarks: np.ndarray,
    sigma_srgb: float,
    rng: np.random.Generator,
) -> np.ndarray:
    del landmarks
    if sigma_srgb <= 0.0:
        return img_bgr.copy()
    noise = rng.normal(0.0, sigma_srgb, size=img_bgr.shape).astype(np.float32)
    return np.clip(img_bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def apply_benign_jpeg(
    img_bgr: np.ndarray,
    landmarks: np.ndarray,
    quality: float,
    rng: np.random.Generator,
) -> np.ndarray:
    del landmarks, rng
    q = int(round(quality))
    if q >= 100:
        return img_bgr.copy()
    ok, enc = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        return img_bgr.copy()
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return dec if dec is not None else img_bgr.copy()


def apply_benign_wb_cast(
    img_bgr: np.ndarray,
    landmarks: np.ndarray,
    shift: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Indoor warm (shift > 0) or cool (shift < 0) white-balance cast in linear light."""
    del landmarks, rng
    if abs(shift) < 1e-6:
        return img_bgr.copy()
    lin = _srgb_to_linear(img_bgr)  # BGR
    b_gain = 1.0 - 0.24 * shift
    g_gain = 1.0
    r_gain = 1.0 + 0.26 * shift
    gains = np.array([b_gain, g_gain, r_gain], dtype=np.float32)[None, None, :]
    # Preserve Rec.709 luminance so exposure level is unchanged
    luma_before = 0.0722 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.2126 * lin[..., 2]
    cast = lin * gains
    luma_after = 0.0722 * cast[..., 0] + 0.7152 * cast[..., 1] + 0.2126 * cast[..., 2]
    cast *= (luma_before / np.maximum(luma_after, 1e-5))[..., None]
    return _linear_to_srgb(cast)


# ---------------------------------------------------------------------------
# 7 Physical degradation families (full-image space, IOD-normalized)
# ---------------------------------------------------------------------------


def _disk_psf(radius_px: float) -> np.ndarray:
    """Anti-aliased circular pillbox defocus PSF via 4x supersampling."""
    r = max(float(radius_px), 0.4)
    half = max(1, int(np.ceil(r + 1.0)))
    ksize = 2 * half + 1
    sub = 4
    grid = (np.arange(ksize * sub, dtype=np.float32) + 0.5) / sub - (half + 0.5)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    inside = (xx * xx + yy * yy <= r * r).astype(np.float32)
    kern = inside.reshape(ksize, sub, ksize, sub).mean(axis=(1, 3))
    s = float(kern.sum())
    return kern / s if s > 1e-6 else np.array([[1.0]], dtype=np.float32)


def apply_defocus_disk(
    img_bgr: np.ndarray,
    landmarks: np.ndarray,
    radius_iod_frac: float,
    rng: np.random.Generator,
) -> np.ndarray:
    del rng
    if radius_iod_frac <= 0.0:
        return img_bgr.copy()
    _, _, _, iod = _eye_frame(landmarks)
    psf = _disk_psf(radius_iod_frac * iod)
    lin = _srgb_to_linear(img_bgr)
    blurred = cv2.filter2D(lin, -1, psf, borderType=cv2.BORDER_REFLECT_101)
    return _linear_to_srgb(blurred)


def _curved_shake_psf(length_px: float, rng: np.random.Generator) -> np.ndarray:
    """Inertial random-walk camera shake trajectory PSF (curved hand tremor).

    Angular increment is scaled by 1/sqrt(steps) so the total bend over the shutter
    exposure stays physically realistic (~45-60 deg) rather than curling into a tight
    isotropic ball when `length_px` (and thus `steps`) grows.
    """
    length = max(float(length_px), 1.0)
    steps = max(24, int(round(length * 4)))
    dt = length / steps
    # Smooth curved exposure: gentle steady curvature + Brownian angular jitter scaled by 1/sqrt(steps)
    steady_curve = float(rng.uniform(-0.85, 0.85)) / steps
    turn_std = 0.75 / float(np.sqrt(steps))

    theta = float(rng.uniform(0.0, 2.0 * np.pi))
    vel = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)
    pos = np.zeros((steps + 1, 2), dtype=np.float32)
    for i in range(steps):
        turn = steady_curve + float(rng.normal(0.0, turn_std))
        c, s = np.cos(turn), np.sin(turn)
        vel = np.array([c * vel[0] - s * vel[1], s * vel[0] + c * vel[1]], dtype=np.float32)
        vel /= max(float(np.linalg.norm(vel)), 1e-6)
        pos[i + 1] = pos[i] + vel * dt

    pos -= pos.mean(axis=0, keepdims=True)
    max_extent = float(np.max(np.abs(pos)))
    ksize = min(max(3, int(2 * np.ceil(max_extent) + 3) | 1), 85)
    center = 0.5 * (ksize - 1)
    kern = np.zeros((ksize, ksize), dtype=np.float32)
    for px, py in pos:
        x = px + center
        y = py + center
        ix, iy = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - ix, y - iy
        for dx, wx in ((0, 1.0 - fx), (1, fx)):
            for dy, wy in ((0, 1.0 - fy), (1, fy)):
                xx, yy = ix + dx, iy + dy
                if 0 <= xx < ksize and 0 <= yy < ksize:
                    kern[yy, xx] += wx * wy
    s = float(kern.sum())
    return kern / s if s > 1e-6 else np.array([[1.0]], dtype=np.float32)


def apply_camera_shake(
    img_bgr: np.ndarray,
    landmarks: np.ndarray,
    traj_iod_frac: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if traj_iod_frac <= 0.0:
        return img_bgr.copy()
    _, _, _, iod = _eye_frame(landmarks)
    psf = _curved_shake_psf(traj_iod_frac * iod, rng)
    lin = _srgb_to_linear(img_bgr)
    shaken = cv2.filter2D(lin, -1, psf, borderType=cv2.BORDER_REFLECT_101)
    return _linear_to_srgb(shaken)


def apply_low_light_isp(
    img_bgr: np.ndarray,
    landmarks: np.ndarray,
    ev_drop: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Linear-light EV drop -> Poisson-Gaussian sensor noise -> partial AE -> bilateral ISP NR."""
    del landmarks
    if ev_drop <= 0.0:
        return img_bgr.copy()
    lin = _srgb_to_linear(img_bgr)
    attenuated = lin * float(2.0 ** (-ev_drop))

    # Shot + read noise in low-photon regime, then capped auto-exposure digital gain
    ae_gain = min(1.65, float(2.0 ** (0.22 * ev_drop)))
    shot_std = np.sqrt(np.maximum(attenuated, 1e-5)) * (0.010 * ev_drop)
    read_std = 0.004 * (1.5 ** (0.5 * ev_drop))
    noisy = attenuated + rng.normal(0.0, 1.0, size=lin.shape).astype(np.float32) * (shot_std + read_std)
    boosted_u8 = _linear_to_srgb(noisy * ae_gain)

    # Mobile/IPC ISP chroma+luma bilateral denoise smearing
    sigma_color = min(45.0, 10.0 + 7.5 * ev_drop)
    return cv2.bilateralFilter(boosted_u8, d=5, sigmaColor=sigma_color, sigmaSpace=3.0)


def apply_overexposure_clip(
    img_bgr: np.ndarray,
    landmarks: np.ndarray,
    ev_gain: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Linear-light positive EV exposure with hard sensor full-well saturation clipping at 1.0."""
    del landmarks, rng
    if ev_gain <= 0.0:
        return img_bgr.copy()
    lin = _srgb_to_linear(img_bgr)
    saturated = np.clip(lin * float(2.0 ** ev_gain), 0.0, 1.0)
    return _linear_to_srgb(saturated)


def apply_side_light_yinyang(
    img_bgr: np.ndarray,
    landmarks: np.ndarray,
    contrast_ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Continuous lateral illumination gradient across face eye-axis with ratio 1 : contrast_ratio."""
    del rng
    if contrast_ratio <= 1.01:
        return img_bgr.copy()
    eye_mid, u_right, _, iod = _eye_frame(landmarks)
    h, w = img_bgr.shape[:2]
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    # Nasal-bridge shadow terminator transitions over [-0.25, +0.25] IOD so cheeks (+/-0.55 IOD)
    # experience the full intended linear-light illumination ratio 1 : contrast_ratio.
    proj = ((xx - eye_mid[0]) * u_right[0] + (yy - eye_mid[1]) * u_right[1]) / max(iod, 12.0)
    # Align direction with existing brighter cheek so graded levels never cancel pre-existing side light
    lin = _srgb_to_linear(img_bgr)
    luma = 0.0722 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.2126 * lin[..., 2]
    r_mask = (proj > 0.15) & (proj < 0.85) & (np.abs(yy - eye_mid[1]) < iod)
    l_mask = (proj < -0.15) & (proj > -0.85) & (np.abs(yy - eye_mid[1]) < iod)
    direction = 1.0 if float(luma[r_mask].mean() if r_mask.any() else 0.5) >= float(luma[l_mask].mean() if l_mask.any() else 0.5) else -1.0
    t = 1.0 / (1.0 + np.exp(-5.5 * direction * proj))  # smooth sigmoid in [0, 1]

    # Bright side slightly above 1, shadow side drops by 1/contrast_ratio in linear light
    hi = min(1.35, float(contrast_ratio ** 0.22))
    lo = hi / float(contrast_ratio)
    gain = (lo + (hi - lo) * t)[..., None]
    return _linear_to_srgb(lin * gain)


def _sample_subject_skin_tile(
    img_bgr: np.ndarray,
    eye_mid: np.ndarray,
    u_right: np.ndarray,
    n_down: np.ndarray,
    iod: float,
    target_h: int,
    target_w: int,
    rng: np.random.Generator,
    cheek_sign: float = 1.0,
) -> np.ndarray:
    """Extract real skin texture from the subject's own cheek to simulate hand occlusion."""
    del rng
    h, w = img_bgr.shape[:2]
    cheek_center = eye_mid + 0.54 * iod * n_down + cheek_sign * 0.34 * iod * u_right
    rad = max(6, int(round(0.22 * iod)))
    cx = int(np.clip(round(float(cheek_center[0])), rad, max(rad, w - 1 - rad)))
    cy = int(np.clip(round(float(cheek_center[1])), rad, max(rad, h - 1 - rad)))
    patch = img_bgr[max(0, cy - rad) : min(h, cy + rad), max(0, cx - rad) : min(w, cx + rad)]
    if patch.size == 0:
        patch = np.full((16, 16, 3), (140, 160, 195), dtype=np.uint8)
    # Smooth micro-features slightly while keeping true skin color & sensor grain
    tile = cv2.resize(patch, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    # Subtle 3D palm/finger shading ridge so texture is non-flat
    xs = np.linspace(-1.0, 1.0, target_w, dtype=np.float32)[None, :, None]
    finger_wave = 1.0 + 0.06 * np.sin(xs * 7.5) - 0.10 * (xs * xs)
    shaded = np.clip(tile.astype(np.float32) * finger_wave, 0, 255).astype(np.uint8)
    return shaded


def apply_rotated_sunglasses(
    img_bgr: np.ndarray,
    landmarks: np.ndarray,
    opacity: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Pose-aligned sunglasses scaled by IOD in original image coordinates."""
    if opacity <= 0.0:
        return img_bgr.copy()
    _, u_right, n_down, iod = _eye_frame(landmarks)
    lm = np.asarray(landmarks, dtype=np.float32)
    angle_deg = float(np.degrees(np.arctan2(u_right[1], u_right[0])))
    h, w = img_bgr.shape[:2]

    mask = np.zeros((h, w), dtype=np.float32)
    rx = max(4, int(round(0.41 * iod)))
    ry = max(3, int(round(0.28 * iod)))
    for eye_pt in (lm[0], lm[1]):
        center = (int(round(float(eye_pt[0]))), int(round(float(eye_pt[1]) + 0.03 * iod)))
        cv2.ellipse(mask, center, (rx, ry), angle_deg, 0, 360, 1.0, -1, cv2.LINE_AA)

    p_bridge_l = lm[0] + 0.30 * iod * u_right - 0.03 * iod * n_down
    p_bridge_r = lm[1] - 0.30 * iod * u_right - 0.03 * iod * n_down
    cv2.line(
        mask,
        (int(round(float(p_bridge_l[0]))), int(round(float(p_bridge_l[1])))),
        (int(round(float(p_bridge_r[0]))), int(round(float(p_bridge_r[1])))),
        1.0,
        max(2, int(round(0.07 * iod))),
        cv2.LINE_AA,
    )

    k_blur = max(3, int(round(0.06 * iod)) | 1)
    alpha = (cv2.GaussianBlur(mask, (k_blur, k_blur), 0) * float(np.clip(opacity, 0.0, 1.0)))[..., None]

    # Tinted lens with diagonal sky reflection highlight
    tint_bgr = np.array(
        [int(rng.integers(18, 48)), int(rng.integers(18, 45)), int(rng.integers(16, 42))],
        dtype=np.float32,
    )
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    glare = 28.0 * np.exp(-((yy - 0.42) ** 2) / 0.008)
    overlay = np.clip(tint_bgr[None, None, :] + glare, 0, 255)
    out = img_bgr.astype(np.float32) * (1.0 - alpha) + overlay * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_skin_hand_eye(
    img_bgr: np.ndarray,
    landmarks: np.ndarray,
    coverage: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Hand/palm progressively sweeping across eyes using the subject's own cheek skin texture.

    `coverage` in (0, 1] advances from outer left eye (0.25) -> full left eye (0.50)
    -> 1.5 eyes (0.75) -> both eyes completely covered (1.00) so severity is truly graded.
    """
    if coverage <= 0.0:
        return img_bgr.copy()
    eye_mid, u_right, n_down, iod = _eye_frame(landmarks)
    h, w = img_bgr.shape[:2]

    cov = float(np.clip(coverage, 0.0, 1.0))
    x_left = -0.95 * iod
    x_right = (-0.95 + 1.90 * cov) * iod
    half_h = (0.14 + 0.18 * cov) * iod
    corners = np.array(
        [
            eye_mid + x_left * u_right - half_h * n_down,
            eye_mid + x_right * u_right - half_h * n_down,
            eye_mid + x_right * u_right + half_h * n_down,
            eye_mid + x_left * u_right + half_h * n_down,
        ],
        dtype=np.int32,
    )
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.fillConvexPoly(mask, corners, 1.0, cv2.LINE_AA)
    k_blur = max(3, int(round(0.08 * iod)) | 1)
    alpha = cv2.GaussianBlur(mask, (k_blur, k_blur), 0)[..., None]

    skin_layer = _sample_subject_skin_tile(img_bgr, eye_mid, u_right, n_down, iod, h, w, rng, cheek_sign=1.0)
    # Cast shadow right outside the palm boundary
    shadow_k = max(5, int(round(0.16 * iod)) | 1)
    shadow = np.clip(cv2.GaussianBlur(mask, (shadow_k, shadow_k), 0) * 1.25 - mask, 0.0, 0.35)[..., None]
    base = img_bgr.astype(np.float32) * (1.0 - shadow)
    out = base * (1.0 - alpha) + skin_layer.astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_lower_face_occlusion(
    img_bgr: np.ndarray,
    landmarks: np.ndarray,
    coverage: float,
    rng: np.random.Generator,
    use_skin_hand: bool = False,
) -> np.ndarray:
    """Lower-face surgical mask or skin-toned hand covering mouth/nose by graded fraction."""
    if coverage <= 0.0:
        return img_bgr.copy()
    eye_mid, u_right, n_down, iod = _eye_frame(landmarks)
    lm = np.asarray(landmarks, dtype=np.float32)
    nose = lm[2]
    mouth_mid = 0.5 * (lm[3] + lm[4])
    h, w = img_bgr.shape[:2]

    # Top edge moves upward from below mouth (low coverage) up over nose bridge (full coverage)
    top_anchor = mouth_mid + (0.22 - 0.80 * float(coverage)) * (mouth_mid - nose + 0.35 * iod * n_down)
    bot_anchor = mouth_mid + 0.72 * iod * n_down
    half_w_top = 0.68 * iod
    half_w_bot = 0.56 * iod

    poly = np.array(
        [
            top_anchor - half_w_top * u_right + 0.10 * iod * n_down,
            top_anchor,
            top_anchor + half_w_top * u_right + 0.10 * iod * n_down,
            bot_anchor + half_w_bot * u_right,
            bot_anchor + 0.10 * iod * n_down,
            bot_anchor - half_w_bot * u_right,
        ],
        dtype=np.int32,
    )
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.fillPoly(mask, [poly], 1.0, cv2.LINE_AA)
    k_blur = max(3, int(round(0.07 * iod)) | 1)
    alpha = cv2.GaussianBlur(mask, (k_blur, k_blur), 0)[..., None]

    if use_skin_hand:
        overlay = _sample_subject_skin_tile(img_bgr, eye_mid, u_right, n_down, iod, h, w, rng).astype(np.float32)
    else:
        palette_bgr = [
            (232, 205, 155),  # medical light blue in BGR
            (238, 238, 238),  # white
            (46, 46, 48),     # charcoal
        ]
        c = np.array(palette_bgr[int(rng.integers(0, len(palette_bgr)))], dtype=np.float32)
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        pleats = 1.0 - 0.07 * (0.5 + 0.5 * np.sin(yy * 55.0))
        overlay = np.clip(c[None, None, :] * pleats, 0, 255)

    out = img_bgr.astype(np.float32) * (1.0 - alpha) + overlay * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Declarative test suites for run_eval.py
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenignCase:
    name: str
    label_zh: str
    param: float
    fn: Callable[[np.ndarray, np.ndarray, float, np.random.Generator], np.ndarray]


@dataclass(frozen=True)
class DegradationSuite:
    name: str
    label_zh: str
    target_metric: str        # metric expected to increase monotonically with level
    metric_transform: str     # "identity", "under_light" (0.5 - light), "over_light" (light - 0.5)
    levels: Tuple[float, ...]
    fn: Callable[[np.ndarray, np.ndarray, float, np.random.Generator], np.ndarray]


BENIGN_CONTROLS: Tuple[BenignCase, ...] = (
    BenignCase("clean", "原图（无变换）", 0.0, apply_benign_sensor_noise),
    BenignCase("sensor_noise_s8", "传感器噪点 (σ=8)", 8.0, apply_benign_sensor_noise),
    BenignCase("jpeg_q50", "JPEG 压缩 (Q=50)", 50.0, apply_benign_jpeg),
    BenignCase("wb_warm", "室内暖黄偏色", 0.85, apply_benign_wb_cast),
    BenignCase("wb_cool", "室内冷白偏色", -0.85, apply_benign_wb_cast),
)


PHYSICAL_SUITES: Tuple[DegradationSuite, ...] = (
    DegradationSuite(
        name="defocus_disk",
        label_zh="圆盘光学失焦",
        target_metric="blur",
        metric_transform="identity",
        levels=(0.0, 0.025, 0.050, 0.080, 0.115),
        fn=apply_defocus_disk,
    ),
    DegradationSuite(
        name="camera_shake",
        label_zh="弯曲轨迹手抖",
        target_metric="blur",
        metric_transform="identity",
        levels=(0.0, 0.06, 0.12, 0.20, 0.30),
        fn=apply_camera_shake,
    ),
    DegradationSuite(
        name="low_light_isp",
        label_zh="暗光噪点+ISP涂抹",
        target_metric="light",
        metric_transform="under_light",
        levels=(0.0, 1.5, 2.8, 4.2, 5.6),
        fn=apply_low_light_isp,
    ),
    DegradationSuite(
        name="overexposure_clip",
        label_zh="强光高光溢出过曝",
        target_metric="light",
        metric_transform="over_light",
        levels=(0.0, 0.9, 1.6, 2.3, 3.1),
        fn=apply_overexposure_clip,
    ),
    DegradationSuite(
        name="side_light_yinyang",
        label_zh="侧光左右阴阳脸",
        target_metric="yinyang",
        metric_transform="identity",
        levels=(1.0, 1.9, 3.2, 5.2, 8.0),
        fn=apply_side_light_yinyang,
    ),
    DegradationSuite(
        name="sunglasses",
        label_zh="旋转镜片墨镜",
        target_metric="occ_eye",
        metric_transform="identity",
        levels=(0.0, 0.45, 0.68, 0.86, 1.0),
        fn=apply_rotated_sunglasses,
    ),
    DegradationSuite(
        name="skin_hand_eye",
        label_zh="本人肤色手挡眼",
        target_metric="occ_eye",
        metric_transform="identity",
        levels=(0.0, 0.25, 0.50, 0.75, 1.0),
        fn=apply_skin_hand_eye,
    ),
    DegradationSuite(
        name="face_mask",
        label_zh="口罩分级遮挡",
        target_metric="occ_mouth",
        metric_transform="identity",
        levels=(0.0, 0.30, 0.55, 0.80, 1.0),
        fn=lambda img, lm, lv, rng: apply_lower_face_occlusion(img, lm, lv, rng, use_skin_hand=False),
    ),
    DegradationSuite(
        name="skin_hand_mouth",
        label_zh="本人肤色手捂嘴",
        target_metric="occ_mouth",
        metric_transform="identity",
        levels=(0.0, 0.30, 0.55, 0.80, 1.0),
        fn=lambda img, lm, lv, rng: apply_lower_face_occlusion(img, lm, lv, rng, use_skin_hand=True),
    ),
)


def extract_severity_score(suite: DegradationSuite, metric_val: float) -> float:
    """Convert raw model output into a 'higher means more degraded' scalar for monotonicity/AUC."""
    if not np.isfinite(metric_val):
        return float("nan")
    if suite.metric_transform == "under_light":
        return float(0.5 - metric_val)
    if suite.metric_transform == "over_light":
        return float(metric_val - 0.5)
    return float(metric_val)


def list_suite_names() -> Sequence[str]:
    return [s.name for s in PHYSICAL_SUITES]
