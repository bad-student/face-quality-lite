"""Pure OpenCV + NumPy online synthetic degradation & occlusion generator.

Operates on aligned 112x112 RGB clean face images (e.g. FFHQ-256 aligned by YuNet).
Design goals:
    1. Zero heavy third-party augmentation dependencies (only cv2 + numpy).
    2. Noise-invariant blur label: sensor noise / JPEG compression are injected
       AFTER y_blur is determined so dark high-ISO noise is never mistaken for sharpness.
    3. Skin-tone fair exposure label: y_light is anchored at 0.5 for normal clean input
       and derived strictly from the applied exposure gain / gamma + clipping severity.
    4. Aligned-coordinate occlusion synthesis: realistic sunglasses / eye patches
       (occ_eye) and surgical masks / scarves / mouth covers (occ_mouth) composited
       prior to blur & exposure degradation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np


@dataclass
class DegradationConfig:
    # Occlusion probabilities
    prob_occ_eye: float = 0.16
    prob_occ_mouth: float = 0.22
    # Blur probabilities
    prob_blur: float = 0.70
    # Exposure probabilities
    prob_light: float = 0.75
    # Post-label sensor noise & JPEG compression
    prob_noise: float = 0.45
    prob_jpeg: float = 0.40
    # Tight-crop warp border simulation
    prob_border_pad: float = 0.12
    # Horizontal flip
    prob_hflip: float = 0.50


def _alpha_blend(dst: np.ndarray, overlay: np.ndarray, mask_f32: np.ndarray) -> np.ndarray:
    """Blend overlay onto dst (both uint8 RGB) using soft mask in [0, 1]."""
    alpha = mask_f32[..., None]
    out = dst.astype(np.float32) * (1.0 - alpha) + overlay.astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_eye_occlusion(img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Synthesize sunglasses or eye-region occlusion on aligned 112x112 RGB face.

    ArcFace 112x112 landmarks: left eye ~(38.3, 51.7), right eye ~(73.5, 51.5).
    """
    h, w = img_rgb.shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    overlay = img_rgb.copy()

    style = rng.choice(["sunglasses", "visor", "hand_patch"], p=[0.65, 0.15, 0.20])
    jx = int(rng.integers(-3, 4))
    jy = int(rng.integers(-3, 4))

    if style == "sunglasses":
        rx = int(rng.integers(12, 18))
        ry = int(rng.integers(8, 13))
        lx, ly = 38 + jx, 52 + jy
        rx_c, ry_c = 74 + jx, 52 + jy

        # Dark tinted or reflective lens color
        base_val = int(rng.integers(8, 55))
        tint = rng.integers(-10, 20, size=3)
        lens_color = tuple(int(np.clip(base_val + t, 5, 95)) for t in tint)
        frame_color = tuple(int(np.clip(base_val - 5, 0, 60)) for _ in range(3))

        # Lens mask (rounded ellipse or aviator-like polygon)
        cv2.ellipse(mask, (lx, ly), (rx, ry), 0, 0, 360, 1.0, -1)
        cv2.ellipse(mask, (rx_c, ry_c), (rx, ry), 0, 0, 360, 1.0, -1)
        # Bridge & temples
        cv2.line(mask, (lx + rx - 2, ly - 1), (rx_c - rx + 2, ry_c - 1), 1.0, thickness=2)
        cv2.line(mask, (max(0, lx - rx), ly - 2), (0, ly - 4), 1.0, thickness=2)
        cv2.line(mask, (min(w - 1, rx_c + rx), ry_c - 2), (w - 1, ry_c - 4), 1.0, thickness=2)

        # Fill overlay with subtle specular reflection gradient
        grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None] * float(rng.uniform(10.0, 35.0))
        lens_layer = np.zeros_like(img_rgb, dtype=np.float32)
        lens_layer[:, :, 0] = lens_color[0] + grad
        lens_layer[:, :, 1] = lens_color[1] + grad
        lens_layer[:, :, 2] = lens_color[2] + grad
        overlay = np.clip(lens_layer, 0, 255).astype(np.uint8)

        # Slight lens opacity variation (0.78 ~ 1.0) so dark-tinted glasses are also covered
        opacity = float(rng.uniform(0.80, 1.0))
        mask = cv2.GaussianBlur(mask, (3, 3), 0.7) * opacity

        out = _alpha_blend(img_rgb, overlay, mask)
        # Draw crisp frame rim
        cv2.ellipse(out, (lx, ly), (rx, ry), 0, 0, 360, frame_color, 1, cv2.LINE_AA)
        cv2.ellipse(out, (rx_c, ry_c), (rx, ry), 0, 0, 360, frame_color, 1, cv2.LINE_AA)
        return out

    if style == "visor":
        y1 = max(0, 41 + jy)
        y2 = min(h, 63 + jy)
        x1 = max(0, 14 + jx)
        x2 = min(w, 98 + jx)
        color = tuple(int(v) for v in rng.integers(10, 75, size=3))
        cv2.rectangle(mask, (x1, y1), (x2, y2), float(rng.uniform(0.85, 1.0)), -1)
        overlay[:, :] = color
        mask = cv2.GaussianBlur(mask, (3, 3), 0.8)
        return _alpha_blend(img_rgb, overlay, mask)

    # Irregular hand / object patch covering one or both eyes
    cover_both = bool(rng.random() < 0.5)
    if cover_both:
        x1, x2 = int(rng.integers(16, 26)), int(rng.integers(86, 98))
    elif rng.random() < 0.5:
        x1, x2 = int(rng.integers(16, 26)), int(rng.integers(52, 62))
    else:
        x1, x2 = int(rng.integers(50, 60)), int(rng.integers(86, 98))
    y1, y2 = int(rng.integers(36, 44)), int(rng.integers(60, 70))
    color = tuple(int(v) for v in rng.integers(25, 220, size=3))
    cv2.rectangle(mask, (x1, y1), (x2, y2), 1.0, -1)
    overlay[:, :] = color
    noise_tex = rng.normal(0, 6, size=overlay.shape)
    overlay = np.clip(overlay.astype(np.float32) + noise_tex, 0, 255).astype(np.uint8)
    mask = cv2.GaussianBlur(mask, (5, 5), 1.0)
    return _alpha_blend(img_rgb, overlay, mask)


def apply_mouth_occlusion(img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Synthesize surgical mask / KN95 / scarf / hand covering nose & mouth.

    ArcFace 112x112 landmarks: nose tip ~(56.0, 71.7), mouth ~(41.5..70.7, 92.3).
    """
    h, w = img_rgb.shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    overlay = np.zeros_like(img_rgb, dtype=np.uint8)

    style = rng.choice(["surgical_mask", "kn95", "scarf_or_hand"], p=[0.55, 0.25, 0.20])
    jx = int(rng.integers(-3, 4))
    jy = int(rng.integers(-4, 5))

    # Realistic mask palettes: medical blue, white, black, light gray, pink/green
    palettes = [
        (155, 200, 235),  # medical light blue
        (235, 238, 242),  # white
        (32, 34, 38),     # black
        (170, 175, 180),  # gray
        (220, 180, 190),  # pale pink
        (165, 205, 185),  # pale green
    ]
    base_color = np.array(palettes[int(rng.integers(0, len(palettes)))], dtype=np.int32)
    jitter = rng.integers(-18, 19, size=3)
    color = tuple(int(np.clip(base_color[i] + jitter[i], 10, 248)) for i in range(3))

    if style in ("surgical_mask", "kn95"):
        nose_top_y = int(np.clip(60 + jy, 54, 72))
        cheek_y = int(np.clip(67 + jy, 60, 78))
        pts = np.array(
            [
                [17 + jx, cheek_y],
                [56 + jx, nose_top_y],
                [95 + jx, cheek_y],
                [90 + jx, min(h - 1, 108 + jy)],
                [56 + jx, h - 1],
                [22 + jx, min(h - 1, 108 + jy)],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 1.0)
        overlay[:, :] = color

        # Add subtle horizontal pleat shading for surgical mask or center seam for KN95
        shade = overlay.astype(np.float32)
        if style == "surgical_mask":
            for py in range(nose_top_y + 8, h - 4, 9):
                cv2.line(shade, (18, py), (94, py), tuple(max(0, c - 22) for c in color), 1)
        else:
            cv2.line(shade, (56 + jx, nose_top_y), (56 + jx, h - 1), tuple(max(0, c - 24) for c in color), 2)

        # Gentle lateral shading for 3D curvature
        x_grid = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :, None]
        shade = shade * (1.0 - 0.14 * (x_grid ** 2))
        overlay = np.clip(shade, 0, 255).astype(np.uint8)

        mask = cv2.GaussianBlur(mask, (3, 3), 0.8)
        out = _alpha_blend(img_rgb, overlay, mask)

        # Thin ear loops
        strap_color = tuple(int(np.clip(c - 10, 10, 240)) for c in color)
        cv2.line(out, (17 + jx, cheek_y + 2), (2, cheek_y - 6), strap_color, 1, cv2.LINE_AA)
        cv2.line(out, (95 + jx, cheek_y + 2), (w - 3, cheek_y - 6), strap_color, 1, cv2.LINE_AA)
        return out

    # Scarf or hand covering mouth/chin area
    top_y = int(rng.integers(66, 84))
    x1 = int(rng.integers(10, 32))
    x2 = int(rng.integers(80, 104))
    patch_color = tuple(int(v) for v in rng.integers(30, 225, size=3))
    cv2.rectangle(mask, (x1, top_y), (x2, h), 1.0, -1)
    overlay[:, :] = patch_color
    overlay = np.clip(overlay.astype(np.float32) + rng.normal(0, 7, size=overlay.shape), 0, 255).astype(np.uint8)
    mask = cv2.GaussianBlur(mask, (5, 5), 1.2)
    return _alpha_blend(img_rgb, overlay, mask)


def _motion_blur_kernel(ksize: int, angle_deg: float) -> np.ndarray:
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0
    center = (ksize / 2.0 - 0.5, ksize / 2.0 - 0.5)
    rot = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (ksize, ksize))
    s = float(kernel.sum())
    return kernel / s if s > 1e-6 else np.ones((ksize, ksize), dtype=np.float32) / (ksize * ksize)


def apply_blur(img_rgb: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, float]:
    """Apply random blur degradation and return (degraded_img, y_blur in [0.1, 1.0])."""
    h, w = img_rgb.shape[:2]
    mode = rng.choice(["gaussian", "motion", "down_up", "isp_smear"], p=[0.35, 0.30, 0.25, 0.10])

    if mode == "gaussian":
        sigma = float(rng.uniform(0.5, 3.5))
        ksize = int(2 * round(2.5 * sigma) + 1)
        ksize = max(3, min(ksize, 19))
        out = cv2.GaussianBlur(img_rgb, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
        y_blur = 0.10 + 0.90 * ((sigma - 0.5) / 3.0)
        return out, float(np.clip(y_blur, 0.0, 1.0))

    if mode == "motion":
        ksize = int(rng.choice([3, 5, 7, 9, 11, 13, 15]))
        angle = float(rng.uniform(0.0, 180.0))
        kernel = _motion_blur_kernel(ksize, angle)
        out = cv2.filter2D(img_rgb, -1, kernel, borderType=cv2.BORDER_REPLICATE)
        y_blur = 0.15 + 0.85 * ((ksize - 3) / 12.0)
        return out, float(np.clip(y_blur, 0.0, 1.0))

    if mode == "down_up":
        small = int(rng.integers(24, 84))
        tmp = cv2.resize(img_rgb, (small, small), interpolation=cv2.INTER_AREA)
        interp = int(rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
        out = cv2.resize(tmp, (w, h), interpolation=interp)
        y_blur = 0.12 + 0.88 * ((84 - small) / 60.0)
        return out, float(np.clip(y_blur, 0.0, 1.0))

    # ISP 3DNR smearing + mild unsharp halo (common on IPC security cameras)
    sigma = float(rng.uniform(1.0, 2.8))
    smeared = cv2.GaussianBlur(img_rgb, (0, 0), sigmaX=sigma)
    detail = smeared.astype(np.float32) - cv2.GaussianBlur(smeared, (5, 5), 1.2).astype(np.float32)
    halo_gain = float(rng.uniform(0.3, 0.9))
    out = np.clip(smeared.astype(np.float32) + halo_gain * detail, 0, 255).astype(np.uint8)
    y_blur = 0.25 + 0.70 * ((sigma - 1.0) / 1.8)
    return out, float(np.clip(y_blur, 0.0, 1.0))


def apply_exposure(img_rgb: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, float]:
    """Apply relative exposure shift (skin-tone fair) and return (img, y_light in [0, 1]).

    Clean reference input is anchored at y_light = 0.5.
    Darker -> [0.0, 0.5), Brighter / clipped -> (0.5, 1.0].
    """
    img_f = img_rgb.astype(np.float32) / 255.0
    if rng.random() < 0.5:
        # Under-exposure: gamma > 1.0 and gain <= 1.0
        severity = float(rng.uniform(0.05, 1.0))  # 0=clean, 1=severely dark
        gamma = 1.0 + 2.6 * severity
        gain = 1.0 - 0.55 * severity
        out_f = np.power(np.clip(img_f, 1e-6, 1.0), gamma) * gain
        y_light = 0.5 * (1.0 - severity)
    else:
        # Over-exposure: gamma < 1.0 and highlight clipping gain >= 1.0
        severity = float(rng.uniform(0.05, 1.0))
        gamma = 1.0 / (1.0 + 1.8 * severity)
        gain = 1.0 + 0.65 * severity
        out_f = np.power(np.clip(img_f, 1e-6, 1.0), gamma) * gain
        y_light = 0.5 + 0.5 * severity

    out = np.clip(out_f * 255.0, 0.0, 255.0).astype(np.uint8)
    return out, float(np.clip(y_light, 0.0, 1.0))


def apply_sensor_noise(img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Inject realistic dark/high-ISO Gaussian + shot noise WITHOUT altering blur labels."""
    sigma = float(rng.uniform(2.0, 16.0))
    noise = rng.normal(0.0, sigma, size=img_rgb.shape).astype(np.float32)
    return np.clip(img_rgb.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)


def apply_jpeg_compression(img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    quality = int(rng.integers(25, 85))
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return img_rgb
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)


def apply_border_warp_artifact(img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate tight-crop black triangles/strips at 112x112 borders from cv2.warpAffine."""
    out = img_rgb.copy()
    h, w = out.shape[:2]
    strip = int(rng.integers(2, 8))
    side = int(rng.integers(0, 4))
    if side == 0:
        out[:strip, :] = 0
    elif side == 1:
        out[h - strip :, :] = 0
    elif side == 2:
        out[:, :strip] = 0
    else:
        out[:, w - strip :] = 0
    return out


def synthesize_sample(
    clean_rgb_112: np.ndarray,
    rng: np.random.Generator,
    cfg: DegradationConfig | None = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Generate one degraded 112x112 RGB training image and its 4 target labels.

    Returns:
        img: uint8 RGB ndarray [112, 112, 3]
        targets: {"blur": [0,1], "light": [0,1], "occ_eye": {0,1}, "occ_mouth": {0,1}}
    """
    cfg = cfg or DegradationConfig()
    img = clean_rgb_112.copy()

    if rng.random() < cfg.prob_hflip:
        img = np.ascontiguousarray(img[:, ::-1, :])

    # 1. Occlusion first (so occluded faces also experience real blur/light/noise)
    occ_eye = 0.0
    occ_mouth = 0.0
    if rng.random() < cfg.prob_occ_eye:
        img = apply_eye_occlusion(img, rng)
        occ_eye = 1.0
    if rng.random() < cfg.prob_occ_mouth:
        img = apply_mouth_occlusion(img, rng)
        occ_mouth = 1.0

    # 2. Blur degradation -> y_blur
    y_blur = 0.0
    if rng.random() < cfg.prob_blur:
        img, y_blur = apply_blur(img, rng)

    # 3. Relative exposure degradation -> y_light (0.5 = clean normal exposure)
    y_light = 0.5
    if rng.random() < cfg.prob_light:
        img, y_light = apply_exposure(img, rng)

    # 4. Optional tight-crop black border artifact
    if rng.random() < cfg.prob_border_pad:
        img = apply_border_warp_artifact(img, rng)

    # 5. Sensor noise & JPEG compression AFTER blur label (forces noise-invariant sharpness)
    if rng.random() < cfg.prob_noise:
        img = apply_sensor_noise(img, rng)
    if rng.random() < cfg.prob_jpeg:
        img = apply_jpeg_compression(img, rng)

    return img, {
        "blur": y_blur,
        "light": y_light,
        "occ_eye": occ_eye,
        "occ_mouth": occ_mouth,
    }
