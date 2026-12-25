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
    prob_occ_eye: float = 0.18
    prob_occ_mouth: float = 0.25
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


def _estimate_cheek_skin_rgb(img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Estimate clean lit cheek/forehead skin RGB using YCrCb skin filtering to match subject tone."""
    ycrcb = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)
    rois_rgb = [img_rgb[60:80, 26:45], img_rgb[60:80, 67:86], img_rgb[20:38, 38:74]]
    rois_ycc = [ycrcb[60:80, 26:45], ycrcb[60:80, 67:86], ycrcb[20:38, 38:74]]
    skin_pixels = []
    for r_rgb, r_ycc in zip(rois_rgb, rois_ycc):
        cr = r_ycc[:, :, 1]
        cb = r_ycc[:, :, 2]
        m = (cr >= 130) & (cr <= 178) & (cb >= 75) & (cb <= 132)
        if int(m.sum()) >= 20:
            skin_pixels.append(r_rgb[m])
    if skin_pixels:
        all_px = np.concatenate(skin_pixels, axis=0).astype(np.float32)
        # Use 60th percentile luminance skin subset so shadows near nose/jaw do not muddy the hand tone
        luma = 0.299 * all_px[:, 0] + 0.587 * all_px[:, 1] + 0.114 * all_px[:, 2]
        lo_q, hi_q = np.percentile(luma, [45.0, 80.0])
        lit = all_px[(luma >= lo_q) & (luma <= hi_q)]
        base = np.median(lit if len(lit) >= 10 else all_px, axis=0).astype(np.float32)
    else:
        base = np.median(img_rgb[60:80, 26:86].reshape(-1, 3), axis=0).astype(np.float32)

    # Stay closely matched to the subject's own skin tone & scene white balance
    gain = float(rng.uniform(0.96, 1.05))
    shift = rng.uniform(-3.0, 3.0, size=3).astype(np.float32)
    return np.clip(base * gain + shift, 35.0, 244.0)


def _render_anatomical_hand(
    img_rgb: np.ndarray,
    palm_cx: float,
    palm_cy: float,
    palm_hw: float,
    angle_deg: float,
    thumb_side: float,
    rng: np.random.Generator,
    finger_spread: float = 0.0,
) -> np.ndarray:
    """Render an anatomical 2.5D skin-toned hand (wrist + palm + 4 fingers + thumb) onto `img_rgb`.

    Coordinate frame (u, v) centered at (palm_cx, palm_cy):
        +u points along the fingers from wrist -> palm -> fingertips.
        +v points across the palm width (thumb sits on `thumb_side` in {-1, +1}).
    Wrist extends far along -u so the hand always enters naturally from the image border.
    """
    h, w = img_rgb.shape[:2]
    W = max(float(palm_hw), 8.0)
    rad = float(np.radians(angle_deg))
    cos_a, sin_a = float(np.cos(rad)), float(np.sin(rad))

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    dx = xx - float(palm_cx)
    dy = yy - float(palm_cy)
    # Local hand coordinates: u along finger direction, v across palm width
    u = dx * cos_a + dy * sin_a
    v = -dx * sin_a + dy * cos_a

    # Soft signed distance helper: positive inside, smooth anti-aliased edge (~1.0 px)
    def _capsule_sdf(pu: np.ndarray, pv: np.ndarray, u0: float, v0: float, u1: float, v1: float, r: float) -> Tuple[np.ndarray, np.ndarray]:
        du, dv = u1 - u0, v1 - v0
        seg_len2 = max(du * du + dv * dv, 1e-6)
        t = np.clip(((pu - u0) * du + (pv - v0) * dv) / seg_len2, 0.0, 1.0)
        dist = np.hypot(pu - (u0 + t * du), pv - (v0 + t * dv))
        return r - dist, np.clip(dist / max(r, 1e-4), 0.0, 1.5)

    # 1. Wrist / forearm extending cleanly off-frame along -u (keep tone consistent with palm/face)
    wrist_hw = 0.74 * W
    wrist_sdf, wrist_norm = _capsule_sdf(u, v, -8.5 * W, 0.0, -0.45 * W, 0.0, wrist_hw)
    wrist_shade = 0.88 + 0.16 * np.sqrt(np.clip(1.0 - np.minimum(wrist_norm, 1.0) ** 2, 0.0, 1.0))
    wrist_shade *= np.clip(1.0 + 0.015 * (u / W), 0.92, 1.01)

    # 2. Palm body (slightly rounded rectangle / dome connecting wrist to knuckles)
    palm_u_rad = 0.90 * W
    palm_v_rad = 0.98 * W
    # Rounded box SDF in (u, v) centered at (0.0, 0.0)
    corner_r = 0.42 * W
    qu = np.abs(u) - (palm_u_rad - corner_r)
    qv = np.abs(v) - (palm_v_rad - corner_r)
    palm_sdf = corner_r - (np.hypot(np.maximum(qu, 0.0), np.maximum(qv, 0.0)) + np.minimum(np.maximum(qu, qv), 0.0))
    palm_r_norm = np.hypot(u / (palm_u_rad * 1.15), v / (palm_v_rad * 1.08))
    palm_shade = 0.90 + 0.15 * np.sqrt(np.clip(1.0 - np.minimum(palm_r_norm, 1.0) ** 2, 0.0, 1.0))

    # Combine wrist + palm smoothly
    body_sdf = np.maximum(wrist_sdf, palm_sdf)
    body_shade = np.where(palm_sdf >= wrist_sdf, palm_shade, wrist_shade)

    # 3. Four anatomically proportioned fingers (index, middle, ring, pinky)
    # Ordered from thumb_side toward pinky side (-thumb_side)
    s = 1.0 if thumb_side >= 0 else -1.0
    v_bases = [s * 0.71 * W, s * 0.24 * W, -s * 0.23 * W, -s * 0.69 * W]
    f_lengths = [1.28 * W, 1.46 * W, 1.32 * W, 0.98 * W]
    f_radii = [0.235 * W, 0.240 * W, 0.230 * W, 0.205 * W]
    # Natural slight splay angles (radians)
    base_splays = [s * 0.06, s * 0.015, -s * 0.025, -s * 0.08]
    u_knuckle = 0.72 * W

    finger_sdf = np.full_like(u, -999.0)
    finger_shade = np.ones_like(u, dtype=np.float32)
    second_best_sdf = np.full_like(u, -999.0)

    for vb, flen, fr, splay in zip(v_bases, f_lengths, f_radii, base_splays):
        ang = splay * (1.0 + 1.8 * finger_spread)
        u1 = u_knuckle + flen * float(np.cos(ang))
        v1 = vb + flen * float(np.sin(ang))
        sdf_i, norm_i = _capsule_sdf(u, v, u_knuckle - 0.15 * W, vb, u1, v1, fr)

        # Cylindrical 3D shading per finger centered around ~1.00 so skin tone stays faithful
        cyl = 0.86 + 0.20 * np.sqrt(np.clip(1.0 - np.minimum(norm_i, 1.0) ** 2, 0.0, 1.0))
        # Subtle inter-phalangeal joint crease at ~45% and ~75% along finger
        t_along = np.clip((u - u_knuckle) / max(flen, 1e-4), 0.0, 1.0)
        joint_crease = (
            1.0
            - 0.05 * np.exp(-((t_along - 0.44) ** 2) / 0.0025)
            - 0.04 * np.exp(-((t_along - 0.74) ** 2) / 0.0020)
        )
        shade_i = cyl * joint_crease

        better = sdf_i > finger_sdf
        second_best_sdf = np.where(better, finger_sdf, np.maximum(second_best_sdf, sdf_i))
        finger_shade = np.where(better, shade_i, finger_shade)
        finger_sdf = np.where(better, sdf_i, finger_sdf)

    # Darken inter-finger seams where two adjacent fingers nearly touch (creates crisp finger separation!)
    seam_gap = np.abs(finger_sdf - second_best_sdf)
    seam_inside = (finger_sdf > -0.5) & (second_best_sdf > -2.0)
    finger_seam = np.where(seam_inside, 0.78 + 0.22 * np.clip(seam_gap / 1.8, 0.0, 1.0), 1.0)
    finger_shade *= finger_seam

    # 4. Thumb angled naturally out from lower palm side
    thumb_u0, thumb_v0 = -0.35 * W, s * 0.68 * W
    thumb_ang = s * float(rng.uniform(0.48, 0.72))
    thumb_len = 1.05 * W
    thumb_u1 = thumb_u0 + thumb_len * float(np.cos(thumb_ang))
    thumb_v1 = thumb_v0 + thumb_len * float(np.sin(thumb_ang))
    thumb_sdf, thumb_norm = _capsule_sdf(u, v, thumb_u0, thumb_v0, thumb_u1, thumb_v1, 0.265 * W)
    thumb_shade = 0.87 + 0.19 * np.sqrt(np.clip(1.0 - np.minimum(thumb_norm, 1.0) ** 2, 0.0, 1.0))

    # Merge palm/wrist, fingers, and thumb
    hand_sdf = np.maximum(np.maximum(body_sdf, finger_sdf), thumb_sdf)
    hand_shade = np.where(
        finger_sdf >= np.maximum(body_sdf, thumb_sdf),
        finger_shade,
        np.where(thumb_sdf >= body_sdf, thumb_shade, body_shade),
    )

    # Subtle knuckle-line crease
    knuckle_crease = 1.0 - 0.05 * np.exp(-((u - (u_knuckle - 0.05 * W)) ** 2) / max((0.14 * W) ** 2, 1.0))
    hand_shade = np.where((u > u_knuckle - 0.35 * W) & (u < u_knuckle + 0.35 * W), hand_shade * knuckle_crease, hand_shade)

    # Gentle overhead lighting centered at 1.00 (preserves face skin luminance)
    light_dir = 1.00 + 0.06 * np.clip(-dy / 56.0, -1.0, 1.0) - 0.03 * np.clip(dx / 56.0, -1.0, 1.0)
    hand_shade = np.clip(hand_shade * light_dir, 0.70, 1.12)

    # Anti-aliased foreground alpha mask (~1.2 px smooth boundary)
    alpha = np.clip((hand_sdf + 0.7) / 1.4, 0.0, 1.0).astype(np.float32)

    # Build skin-toned RGB hand layer with fine skin texture grain
    base_skin_rgb = _estimate_cheek_skin_rgb(img_rgb, rng)
    grain = rng.normal(0.0, 2.8, size=(h, w, 3)).astype(np.float32)
    hand_rgb = np.clip(base_skin_rgb[None, None, :] * hand_shade[..., None] + grain, 0.0, 255.0).astype(np.uint8)

    # Realistic directional drop shadow cast by the hand onto the face behind it
    sh_dx = int(rng.integers(2, 5))
    sh_dy = int(rng.integers(3, 6))
    shifted_alpha = np.zeros_like(alpha)
    y_dst_start, y_dst_end = max(0, sh_dy), min(h, h + sh_dy)
    x_dst_start, x_dst_end = max(0, sh_dx), min(w, w + sh_dx)
    shifted_alpha[y_dst_start:y_dst_end, x_dst_start:x_dst_end] = alpha[
        y_dst_start - sh_dy : y_dst_end - sh_dy,
        x_dst_start - sh_dx : x_dst_end - sh_dx,
    ]
    shadow_soft = cv2.GaussianBlur(shifted_alpha, (9, 9), 2.8)
    shadow_strength = float(rng.uniform(0.28, 0.44))
    shadow = np.clip(shadow_soft * (1.0 - alpha), 0.0, 1.0) * shadow_strength
    face_shadowed = np.clip(img_rgb.astype(np.float32) * (1.0 - shadow[..., None]), 0.0, 255.0).astype(np.uint8)

    return _alpha_blend(face_shadowed, hand_rgb, alpha)


def apply_eye_occlusion(
    img_rgb: np.ndarray,
    rng: np.random.Generator,
    style: str | None = None,
) -> np.ndarray:
    """Synthesize sunglasses, visor, skin-toned hand, or generic patch over eye region.

    ArcFace 112x112 landmarks: left eye ~(38.3, 51.7), right eye ~(73.5, 51.5).
    """
    h, w = img_rgb.shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    overlay = img_rgb.copy()

    if style is None:
        style = str(rng.choice(["sunglasses", "visor", "skin_hand", "hand_patch"], p=[0.50, 0.10, 0.28, 0.12]))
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

    if style == "skin_hand":
        # Anatomical life-size hand entering naturally from lower-left / left / right to cover 1 or both eyes
        from_left = bool(rng.random() < 0.5)
        cover_both = bool(rng.random() < 0.55)
        palm_hw = float(rng.uniform(14.0, 17.5))
        spread = float(rng.uniform(0.0, 0.28))
        if from_left:
            # Wrist exits left/lower-left border; fingers point rightward/slightly upward across eyes
            palm_cx = float(rng.uniform(44.0, 56.0)) if cover_both else float(rng.uniform(16.0, 26.0))
            palm_cy = 52.0 + float(rng.uniform(-2.0, 4.0))
            angle = float(rng.uniform(-22.0, 4.0))
            thumb_side = 1.0  # thumb downward (+v = +y when angle=0)
        else:
            # Wrist exits right/lower-right border; fingers point leftward/slightly upward across eyes
            palm_cx = float(rng.uniform(56.0, 68.0)) if cover_both else float(rng.uniform(86.0, 96.0))
            palm_cy = 52.0 + float(rng.uniform(-2.0, 4.0))
            angle = 180.0 + float(rng.uniform(-4.0, 22.0))
            thumb_side = -1.0  # thumb downward (+y corresponds to -v when angle=180)
        return _render_anatomical_hand(
            img_rgb,
            palm_cx=palm_cx,
            palm_cy=palm_cy,
            palm_hw=palm_hw,
            angle_deg=angle,
            thumb_side=thumb_side,
            rng=rng,
            finger_spread=spread,
        )

    # Irregular non-skin object patch covering one or both eyes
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


def apply_mouth_occlusion(
    img_rgb: np.ndarray,
    rng: np.random.Generator,
    style: str | None = None,
) -> np.ndarray:
    """Synthesize surgical mask / KN95 / same-subject skin hand / scarf covering nose & mouth.

    ArcFace 112x112 landmarks: nose tip ~(56.0, 71.7), mouth ~(41.5..70.7, 92.3).
    """
    h, w = img_rgb.shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    overlay = np.zeros_like(img_rgb, dtype=np.uint8)

    if style is None:
        style = str(rng.choice(["surgical_mask", "kn95", "skin_hand", "scarf_or_hand"], p=[0.42, 0.20, 0.28, 0.10]))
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

    if style == "skin_hand":
        # Anatomical life-size hand entering from bottom-left, bottom-right, or side to cover mouth/chin
        from_left = bool(rng.random() < 0.5)
        diagonal = bool(rng.random() < 0.65)
        palm_hw = float(rng.uniform(14.0, 17.5))
        spread = float(rng.uniform(0.0, 0.25))
        if diagonal:
            # Hand reaching diagonally upward from lower-left or lower-right to cup mouth/nose-tip
            if from_left:
                palm_cx = float(rng.uniform(36.0, 46.0))
                palm_cy = float(rng.uniform(98.0, 106.0))
                angle = float(rng.uniform(-34.0, -18.0))
                thumb_side = -1.0  # thumb tucked on upper side near cheek
            else:
                palm_cx = float(rng.uniform(66.0, 76.0))
                palm_cy = float(rng.uniform(98.0, 106.0))
                angle = float(rng.uniform(-162.0, -146.0))
                thumb_side = 1.0
        else:
            # Hand sweeping horizontally across mouth from left or right edge
            if from_left:
                palm_cx = float(rng.uniform(36.0, 48.0))
                palm_cy = float(rng.uniform(91.0, 98.0))
                angle = float(rng.uniform(-10.0, 6.0))
                thumb_side = -1.0
            else:
                palm_cx = float(rng.uniform(64.0, 76.0))
                palm_cy = float(rng.uniform(91.0, 98.0))
                angle = 180.0 + float(rng.uniform(-6.0, 10.0))
                thumb_side = 1.0
        return _render_anatomical_hand(
            img_rgb,
            palm_cx=palm_cx,
            palm_cy=palm_cy,
            palm_hw=palm_hw,
            angle_deg=angle,
            thumb_side=thumb_side,
            rng=rng,
            finger_spread=spread,
        )

    # Scarf or generic object covering mouth/chin area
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
