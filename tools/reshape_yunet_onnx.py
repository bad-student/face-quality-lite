"""Reshape OpenCV Zoo YuNet ONNX (default 640x640) to any static multiple-of-32 input (e.g. 320x320).

Usage:
    python3 tools/reshape_yunet_onnx.py \
        --input weights/yunet_640x640.onnx \
        --output weights/yunet_320x320.onnx \
        --width 320 --height 320
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


def reshape_yunet_onnx(src: Path, dst: Path, width: int, height: int) -> None:
    if width % 32 != 0 or height % 32 != 0:
        raise ValueError(f"YuNet input width/height must be divisible by 32, got {width}x{height}")

    model = onnx.load(str(src))
    if model.ir_version > 9:
        model.ir_version = 9

    # Update input static shape [1, 3, H, W]
    inp = model.graph.input[0]
    inp.type.tensor_type.shape.dim[0].dim_value = 1
    inp.type.tensor_type.shape.dim[1].dim_value = 3
    inp.type.tensor_type.shape.dim[2].dim_value = height
    inp.type.tensor_type.shape.dim[3].dim_value = width

    # Clear cached intermediate value_info and update output spatial cell counts
    del model.graph.value_info[:]
    for out in model.graph.output:
        dims = out.type.tensor_type.shape.dim
        if len(dims) == 3:
            for stride in (8, 16, 32):
                if out.name.endswith(f"_{stride}"):
                    dims[0].dim_value = 1
                    dims[1].dim_value = (height // stride) * (width // stride)
                    break

    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))

    # Smoke verify in ONNX Runtime
    sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    dummy = np.zeros((1, 3, height, width), dtype=np.float32)
    outs = sess.run(None, {sess.get_inputs()[0].name: dummy})
    print(f"Reshaped {src} -> {dst} ({width}x{height}) OK | outputs={[(o.name, list(a.shape)) for o, a in zip(sess.get_outputs(), outs)]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reshape YuNet ONNX to static WxH")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=320)
    args = parser.parse_args()
    reshape_yunet_onnx(args.input, args.output, args.width, args.height)


if __name__ == "__main__":
    main()
