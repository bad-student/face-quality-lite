"""Stage 1 geometry: 5-point pose estimation, Umeyama 112x112 alignment, & safe boundary check."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from .types import PoseAngles

# Standard ArcFace 112x112 5-point alignment template:
# [left_eye, right_eye, nose_tip, left_mouth, right_mouth] (viewer perspective)
K_ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

# Frontal h_upper / h_lower zero-point calibrated for YuNet (WIDER FACE 5-point nose tip)
DEFAULT_PITCH_ZERO_RATIO = 1.42


def estimate_umeyama_2d(src: np.ndarray, dst: np.ndarray = K_ARCFACE_DST) -> np.ndarray:
    """Compute 2x3 similarity transform matrix mapping src (5, 2) -> dst (5, 2)."""
    src_f = np.asarray(src, dtype=np.float64)
    dst_f = np.asarray(dst, dtype=np.float64)
    n = src_f.shape[0]

    src_mean = src_f.mean(axis=0)
    dst_mean = dst_f.mean(axis=0)
    src_demean = src_f - src_mean
    dst_demean = dst_f - dst_mean

    cov = (dst_demean.T @ src_demean) / float(n)
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0.0:
        d[1] = -1.0

    rot = u @ np.diag(d) @ vt
    var_src = float(np.sum(src_demean ** 2) / float(n))
    scale = float(np.sum(s * d) / (var_src + 1e-12))
    trans = dst_mean - scale * (rot @ src_mean)

    mat = np.zeros((2, 3), dtype=np.float32)
    mat[:, :2] = (scale * rot).astype(np.float32)
    mat[:, 2] = trans.astype(np.float32)
    return mat


def align_face_112(
    img_bgr: np.ndarray,
    landmarks: np.ndarray,
    border_mode: int = cv2.BORDER_CONSTANT,
) -> Tuple[np.ndarray, np.ndarray]:
    """Warp input BGR image into shared 112x112 RGB aligned face and return (aligned_rgb, M_2x3)."""
    mat = estimate_umeyama_2d(landmarks, K_ARCFACE_DST)
    aligned_bgr = cv2.warpAffine(
        img_bgr,
        mat,
        (112, 112),
        flags=cv2.INTER_LINEAR,
        borderMode=border_mode,
        borderValue=(0, 0, 0),
    )
    aligned_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
    return aligned_rgb, mat


def check_safe_boundary(
    mat_2x3: np.ndarray,
    img_w: int,
    img_h: int,
    safe_box: Tuple[float, float, float, float] = (8.0, 8.0, 104.0, 106.0),
) -> bool:
    """Verify via inverse Umeyama matrix that the inner aligned core lies inside source image.

    Naturally Roll-invariant and prevents clipped half-faces from passing while
    allowing tight ID photos whose outer 112x112 corners sit near the hairline.
    """
    a = mat_2x3[:, :2].astype(np.float64)
    det = float(np.linalg.det(a))
    if abs(det) < 1e-8:
        return False

    inv_mat = cv2.invertAffineTransform(mat_2x3.astype(np.float64))
    x1, y1, x2, y2 = safe_box
    corners = np.array(
        [
            [x1, y1, 1.0],
            [x2, y1, 1.0],
            [x2, y2, 1.0],
            [x1, y2, 1.0],
        ],
        dtype=np.float64,
    )
    src_pts = corners @ inv_mat.T  # (4, 2)
    margin = 1e-3
    in_x = np.all((src_pts[:, 0] >= -margin) & (src_pts[:, 0] <= img_w - 1 + margin))
    in_y = np.all((src_pts[:, 1] >= -margin) & (src_pts[:, 1] <= img_h - 1 + margin))
    return bool(in_x and in_y)


def estimate_pose_5pt(
    landmarks: np.ndarray,
    max_roll: float = 25.0,
    max_yaw: float = 20.0,
    max_pitch: float = 20.0,
    pitch_zero_ratio: float = DEFAULT_PITCH_ZERO_RATIO,
) -> PoseAngles:
    """Estimate Roll, Yaw, Pitch (degrees) and pose score S_pose in [0, 1] from 5 landmarks.

    Uses signed projections along face-local axes (u along eyes, n_down perpendicular)
    so severe up/down tilts or inverted points are cleanly rejected as invalid.
    """
    lm = np.asarray(landmarks, dtype=np.float64)
    le, re, nose, ml, mr = lm[0], lm[1], lm[2], lm[3], lm[4]

    v_eye = re - le
    d_eye = float(np.linalg.norm(v_eye))
    if d_eye < 1e-3:
        return PoseAngles(0.0, 0.0, 0.0, 999.0, 0.0, valid=False, score=0.0)

    u = v_eye / d_eye
    # Downward unit normal in image coords (+x right, +y down)
    n_down = np.array([-u[1], u[0]], dtype=np.float64)

    roll = float(np.degrees(np.arctan2(v_eye[1], v_eye[0])))

    d_l = float(np.dot(nose - le, u))
    d_r = float(np.dot(re - nose, u))
    signed_yaw_ratio = (d_r - d_l) / (d_eye + 1e-5)
    yaw_ratio = abs(signed_yaw_ratio)
    yaw = float(signed_yaw_ratio * 55.0)

    eye_mid = 0.5 * (le + re)
    mouth_mid = 0.5 * (ml + mr)
    h_upper = float(np.dot(nose - eye_mid, n_down))
    h_lower = float(np.dot(mouth_mid - nose, n_down))

    if h_upper <= 1e-3 or h_lower <= 1e-3:
        return PoseAngles(roll, yaw, 90.0 if h_upper <= 0 else -90.0, yaw_ratio, 0.0, valid=False, score=0.0)

    r_p = h_upper / (h_lower + 1e-5)
    pitch = float(np.log(r_p / max(pitch_zero_ratio, 1e-3)) * 35.0)

    score = compute_pose_score(roll, yaw, pitch, max_roll=max_roll, max_yaw=max_yaw, max_pitch=max_pitch)
    return PoseAngles(
        roll=roll,
        yaw=yaw,
        pitch=pitch,
        yaw_ratio=yaw_ratio,
        pitch_ratio=r_p,
        valid=True,
        score=score,
    )


def compute_pose_score(
    roll: float,
    yaw: float,
    pitch: float,
    max_roll: float = 25.0,
    max_yaw: float = 20.0,
    max_pitch: float = 20.0,
) -> float:
    """Compute pose quality score S_pose in [0, 1].

    Out-of-plane Yaw (0.45) and Pitch (0.40) carry higher penalty than in-plane Roll (0.15)
    because 2D Umeyama alignment corrects Roll without self-occlusion loss.
    """
    r_pen = min(1.0, abs(roll) / max(max_roll, 1e-5))
    y_pen = min(1.0, abs(yaw) / max(max_yaw, 1e-5))
    p_pen = min(1.0, abs(pitch) / max(max_pitch, 1e-5))
    return float(np.clip(1.0 - (0.45 * y_pen + 0.40 * p_pen + 0.15 * r_pen), 0.0, 1.0))
