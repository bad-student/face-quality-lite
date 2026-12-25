"""Stage 1: YuNet ONNX Runtime detector with EXIF/rotation correction & small-face refinement.

Compatible with official OpenCV Zoo `face_detection_yunet_2023mar.onnx`
(12 outputs: cls/obj/bbox/kps across strides 8, 16, 32) as well as single-tensor
fused [N, 15] outputs for custom/test exports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import warnings

import cv2
import numpy as np
import onnxruntime as ort

from .types import BBox, DetectedFace


def load_image_exif_bgr(path: str | Path) -> np.ndarray:
    """Read image from disk with EXIF Orientation applied (zero Pillow dependency).

    Uses OpenCV 4.x IMREAD_COLOR via numpy buffer (handles EXIF orientation and
    non-ASCII paths cleanly), falling back to Pillow only if OpenCV cannot decode.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Failed to load image: {path}")

    buf = np.fromfile(str(p), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size > 0 else None
    if bgr is not None:
        return bgr

    try:
        from PIL import Image, ImageOps

        with Image.open(p) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img)
            rgb = np.array(pil_img.convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception as exc:
        raise RuntimeError(f"Failed to decode image: {path}") from exc


def rotate_image_cw(img: np.ndarray, angle_deg: int) -> np.ndarray:
    angle = angle_deg % 360
    if angle == 0:
        return img
    if angle == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"Unsupported right-angle rotation: {angle_deg}")


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> List[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


class YuNetDetector:
    """ONNX Runtime wrapper for YuNet face + 5-landmark detection."""

    STRIDES = (8, 16, 32)

    def __init__(
        self,
        model_path: str,
        input_size: Tuple[int, int] = (320, 320),
        score_threshold: float = 0.50,
        nms_threshold: float = 0.40,
        providers: Optional[Sequence[str]] = None,
    ) -> None:
        self.input_w, self.input_h = int(input_size[0]), int(input_size[1])
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_opts,
            providers=list(providers or ["CPUExecutionProvider"]),
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

        # Respect static spatial dimensions embedded in the ONNX model (e.g. 640x640 vs 320x320)
        in_shape = self.session.get_inputs()[0].shape
        if len(in_shape) == 4 and isinstance(in_shape[2], int) and isinstance(in_shape[3], int):
            static_h, static_w = int(in_shape[2]), int(in_shape[3])
            if (static_w, static_h) != (self.input_w, self.input_h):
                warnings.warn(
                    f"YuNet ONNX has static input shape {static_w}x{static_h}, overriding configured "
                    f"input_size {self.input_w}x{self.input_h}. Use tools/reshape_yunet_onnx.py if unintended.",
                    UserWarning,
                    stacklevel=2,
                )
            self.input_h = static_h
            self.input_w = static_w

    def _letterbox(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        h, w = img_bgr.shape[:2]
        scale = min(self.input_w / max(w, 1), self.input_h / max(h, 1))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((self.input_h, self.input_w, 3), 114, dtype=np.uint8)
        pad_x = (self.input_w - new_w) // 2
        pad_y = (self.input_h - new_h) // 2
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
        return canvas, scale, pad_x, pad_y

    def _decode_outputs(
        self,
        outputs: Sequence[np.ndarray],
        score_thresh: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode either 12-head YuNet 2023mar outputs or fused [1, N, 15] / [N, 15] output."""
        if len(outputs) == 1:
            arr = np.asarray(outputs[0], dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[0]
            if arr.size == 0:
                return np.empty((0, 4), np.float32), np.empty((0,), np.float32), np.empty((0, 5, 2), np.float32)
            scores = arr[:, 4]
            mask = scores >= score_thresh
            arr = arr[mask]
            if len(arr) == 0:
                return np.empty((0, 4), np.float32), np.empty((0,), np.float32), np.empty((0, 5, 2), np.float32)
            boxes = arr[:, :4]
            kps = arr[:, 5:15].reshape(-1, 5, 2)
            return boxes, arr[:, 4], kps

        # Map output names by prefix & stride (e.g. cls_8, obj_16, bbox_32, kps_8)
        by_name: Dict[str, np.ndarray] = {name: np.asarray(out, dtype=np.float32) for name, out in zip(self.output_names, outputs)}

        all_boxes: List[np.ndarray] = []
        all_scores: List[np.ndarray] = []
        all_kps: List[np.ndarray] = []

        for idx, stride in enumerate(self.STRIDES):
            cls_arr = by_name.get(f"cls_{stride}", outputs[idx] if len(outputs) == 12 else None)
            obj_arr = by_name.get(f"obj_{stride}", outputs[idx + 3] if len(outputs) == 12 else None)
            bbox_arr = by_name.get(f"bbox_{stride}", outputs[idx + 6] if len(outputs) == 12 else None)
            kps_arr = by_name.get(f"kps_{stride}", outputs[idx + 9] if len(outputs) == 12 else None)
            if cls_arr is None or obj_arr is None or bbox_arr is None or kps_arr is None:
                raise RuntimeError(f"Unexpected YuNet ONNX output names: {self.output_names}")

            cls_f = cls_arr.reshape(-1)
            obj_f = obj_arr.reshape(-1)
            bbox_f = bbox_arr.reshape(-1, 4)
            kps_f = kps_arr.reshape(-1, 10)

            scores = np.sqrt(np.clip(cls_f, 0.0, 1.0) * np.clip(obj_f, 0.0, 1.0))
            keep = np.where(scores >= score_thresh)[0]
            if keep.size == 0:
                continue

            cols = self.input_w // stride
            rows = self.input_h // stride
            gy = (keep // cols).astype(np.float32)
            gx = (keep % cols).astype(np.float32)

            b = bbox_f[keep]
            cx = (gx + b[:, 0]) * stride
            cy = (gy + b[:, 1]) * stride
            bw = np.exp(np.clip(b[:, 2], -10.0, 10.0)) * stride
            bh = np.exp(np.clip(b[:, 3], -10.0, 10.0)) * stride
            x1 = cx - 0.5 * bw
            y1 = cy - 0.5 * bh
            x2 = cx + 0.5 * bw
            y2 = cy + 0.5 * bh
            boxes = np.stack([x1, y1, x2, y2], axis=1)

            k = kps_f[keep].reshape(-1, 5, 2)
            k_x = (gx[:, None] + k[:, :, 0]) * stride
            k_y = (gy[:, None] + k[:, :, 1]) * stride
            kps = np.stack([k_x, k_y], axis=2)

            all_boxes.append(boxes)
            all_scores.append(scores[keep])
            all_kps.append(kps)

        if not all_boxes:
            return np.empty((0, 4), np.float32), np.empty((0,), np.float32), np.empty((0, 5, 2), np.float32)

        return (
            np.concatenate(all_boxes, axis=0),
            np.concatenate(all_scores, axis=0),
            np.concatenate(all_kps, axis=0),
        )

    def detect(
        self,
        img_bgr: np.ndarray,
        score_threshold: Optional[float] = None,
    ) -> List[DetectedFace]:
        """Run single-pass YuNet detection and return faces in original image coordinates."""
        thresh = self.score_threshold if score_threshold is None else float(score_threshold)
        canvas, scale, pad_x, pad_y = self._letterbox(img_bgr)
        blob = np.transpose(canvas.astype(np.float32), (2, 0, 1))[None, ...]  # NCHW BGR [0, 255]

        outputs = self.session.run(None, {self.input_name: blob})
        boxes, scores, kps = self._decode_outputs(outputs, thresh)
        if len(boxes) == 0:
            return []

        keep = _nms_xyxy(boxes, scores, self.nms_threshold)
        faces: List[DetectedFace] = []
        img_h, img_w = img_bgr.shape[:2]

        for idx in keep:
            b = boxes[idx].copy()
            b[[0, 2]] = (b[[0, 2]] - pad_x) / scale
            b[[1, 3]] = (b[[1, 3]] - pad_y) / scale
            b[[0, 2]] = np.clip(b[[0, 2]], 0.0, float(img_w))
            b[[1, 3]] = np.clip(b[[1, 3]], 0.0, float(img_h))

            lm = kps[idx].copy()
            lm[:, 0] = (lm[:, 0] - pad_x) / scale
            lm[:, 1] = (lm[:, 1] - pad_y) / scale

            faces.append(
                DetectedFace(
                    bbox=BBox(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                    score=float(scores[idx]),
                    landmarks=lm.astype(np.float32),
                )
            )
        return faces

    def detect_with_auto_rotate(
        self,
        img_bgr: np.ndarray,
        enable_auto_rotate: bool = False,
        score_threshold: Optional[float] = None,
        high_score_threshold: Optional[float] = None,
    ) -> Tuple[np.ndarray, List[DetectedFace], int]:
        """Detect faces with optional 90/270/180 right-angle recovery for EXIF-less images."""
        faces = self.detect(img_bgr, score_threshold=score_threshold)
        if faces:
            if enable_auto_rotate:
                # Check if primary face is sideways/upside-down via eye->mouth downward vector
                primary = max(faces, key=lambda f: f.bbox.area)
                eye_mid = 0.5 * (primary.landmarks[0] + primary.landmarks[1])
                mouth_mid = 0.5 * (primary.landmarks[3] + primary.landmarks[4])
                vec = mouth_mid - eye_mid
                angle_from_down = float(np.degrees(np.arctan2(vec[0], vec[1])))
                if abs(angle_from_down) > 60.0:
                    # Snap to nearest 90-degree CW rotation that makes face upright
                    rot_cw = (int(round(angle_from_down / 90.0)) * 90) % 360
                    if rot_cw != 0:
                        rotated = rotate_image_cw(img_bgr, rot_cw)
                        r_faces = self.detect(rotated, score_threshold=score_threshold)
                        if r_faces:
                            return rotated, r_faces, rot_cw

                # Guard against a low-confidence 0-degree background false positive
                # preventing 90/270/180 recovery on a genuinely rotated photo.
                best_0_score = max(f.score for f in faces)
                if high_score_threshold is not None and best_0_score < high_score_threshold:
                    best_rot_result: Optional[Tuple[np.ndarray, List[DetectedFace], int, float]] = None
                    for rot_cw in (90, 270, 180):
                        rotated = rotate_image_cw(img_bgr, rot_cw)
                        r_faces = self.detect(rotated, score_threshold=score_threshold)
                        if not r_faces:
                            continue
                        r_score = max(f.score for f in r_faces)
                        if best_rot_result is None or r_score > best_rot_result[3]:
                            best_rot_result = (rotated, r_faces, rot_cw, r_score)
                    if best_rot_result is not None and (
                        best_rot_result[3] >= high_score_threshold or best_rot_result[3] > best_0_score + 0.15
                    ):
                        return best_rot_result[0], best_rot_result[1], best_rot_result[2]
            return img_bgr, faces, 0

        if not enable_auto_rotate:
            return img_bgr, [], 0

        for rot_cw in (90, 270, 180):
            rotated = rotate_image_cw(img_bgr, rot_cw)
            r_faces = self.detect(rotated, score_threshold=score_threshold)
            if r_faces:
                return rotated, r_faces, rot_cw
        return img_bgr, [], 0

    def refine_small_face(
        self,
        img_bgr: np.ndarray,
        face: DetectedFace,
        small_face_px: float = 64.0,
        expand_ratio: float = 1.8,
        score_threshold: Optional[float] = None,
    ) -> DetectedFace:
        """2nd-pass ROI refinement when face in 320x320 detection canvas is smaller than small_face_px."""
        img_h, img_w = img_bgr.shape[:2]
        scale = min(self.input_w / max(img_w, 1), self.input_h / max(img_h, 1))
        det_min_side = min(face.bbox.width, face.bbox.height) * scale
        if det_min_side >= small_face_px:
            return face

        cx = 0.5 * (face.bbox.xmin + face.bbox.xmax)
        cy = 0.5 * (face.bbox.ymin + face.bbox.ymax)
        half_side = 0.5 * max(face.bbox.width, face.bbox.height) * expand_ratio

        rx1 = max(0, int(np.floor(cx - half_side)))
        ry1 = max(0, int(np.floor(cy - half_side)))
        rx2 = min(img_w, int(np.ceil(cx + half_side)))
        ry2 = min(img_h, int(np.ceil(cy + half_side)))
        if rx2 - rx1 < 16 or ry2 - ry1 < 16:
            return face

        roi = img_bgr[ry1:ry2, rx1:rx2]
        roi_faces = self.detect(roi, score_threshold=score_threshold)
        if not roi_faces:
            return face

        # Map ROI detections back to original coordinates and match primary face by max IoU
        best_face: Optional[DetectedFace] = None
        best_iou = 0.0
        for rf in roi_faces:
            mapped_box = BBox(
                rf.bbox.xmin + rx1,
                rf.bbox.ymin + ry1,
                rf.bbox.xmax + rx1,
                rf.bbox.ymax + ry1,
            )
            iou = mapped_box.iou(face.bbox)
            if iou > best_iou:
                best_iou = iou
                mapped_lm = rf.landmarks.copy()
                mapped_lm[:, 0] += rx1
                mapped_lm[:, 1] += ry1
                best_face = DetectedFace(
                    bbox=mapped_box,
                    score=rf.score,
                    landmarks=mapped_lm,
                )
        return best_face if (best_face is not None and best_iou >= 0.30) else face


def select_primary_face(
    faces: Sequence[DetectedFace],
    main_face_area_ratio: float = 3.0,
) -> Tuple[Optional[DetectedFace], bool]:
    """Select dominant main face or flag unexpected multi-face scenes.

    Returns:
        (primary_face, is_multiple_faces_error)
    """
    if not faces:
        return None, False
    if len(faces) == 1:
        return faces[0], False

    ordered = sorted(faces, key=lambda f: f.bbox.area, reverse=True)
    largest, second = ordered[0], ordered[1]
    if second.bbox.area <= 1e-6 or (largest.bbox.area / second.bbox.area) >= main_face_area_ratio:
        return largest, False
    return None, True
