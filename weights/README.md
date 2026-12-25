# Model Weights Specification

Place the three static-shape ONNX models in this directory before running the full pipeline:

| Filename | Stage | Input Spec | Output Spec | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `yunet_320x320.onnx` | Stage 1 | `[1, 3, 320, 320]` float32 BGR `[0, 255]` | 12 heads (`cls/obj/bbox/kps` at strides `8/16/32`) | Official OpenCV Zoo `face_detection_yunet_2023mar.onnx` (MIT) |
| `blurlight_112x112.onnx` | Stage 2A | `[1, 3, 112, 112]` float32 RGB `(x - 127.5) / 128.0` | `logits: [1, 4]` (`blur, light, occ_eye, occ_mouth`) | Exported by `train/blurlight/export_onnx.py` (Sigmoid applied in CPU FP32) |
| `w600k_mbf.onnx` | Stage 3 | `[1, 3, 112, 112]` float32 RGB `(x - 127.5) / 128.0` | `embedding: [1, D]` unnormalized (e.g. `D=512` or `256`) | InsightFace / `arcface_torch` MobileFaceNet (`mbf`), L2-normalized in CPU FP32 |

## Quick Download (YuNet MIT)

```bash
curl -L -o weights/yunet_320x320.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
# Official ONNX defaults to static 640x640; reshape losslessly to 320x320 for 3.3x faster CPU inference:
python3 tools/reshape_yunet_onnx.py --input weights/yunet_320x320.onnx --output weights/yunet_320x320.onnx --width 320 --height 320
```

> Note: Check dataset & pretrained weight licensing before commercial deployment (e.g. `InsightFace` pretrained weights and `FFHQ` carry non-commercial restrictions).
