"""Export trained BlurLightNet checkpoint to static-shape ONNX (linear logits).

Outputs:
    logits: [1, 4] float32 = [blur_logit, light_logit, occ_eye_logit, occ_mouth_logit]
Sigmoid is deliberately kept out of the ONNX graph so INT8 quantization avoids
saturation-region truncation and CPU FP32 post-processing stays exact.

Usage:
    python -m train.blurlight.export_onnx \
        --ckpt checkpoints/blurlight/best.pth \
        --output weights/blurlight_112x112.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from .model import BlurLightNet


class _LogitsWrapper(nn.Module):
    def __init__(self, model: BlurLightNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.forward_logits(x)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export BlurLightNet to static ONNX")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to best.pth")
    parser.add_argument("--output", type=Path, default=Path("weights/blurlight_112x112.onnx"))
    parser.add_argument("--opset", type=int, default=12)
    parser.add_argument("--no-simplify", action="store_true")
    args = parser.parse_args()

    model = BlurLightNet()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()

    wrapper = _LogitsWrapper(model).eval()
    dummy = torch.randn(1, 3, 112, 112, dtype=torch.float32)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        str(args.output),
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
    )

    onnx_model = onnx.load(str(args.output))
    if onnx_model.ir_version > 9:
        onnx_model.ir_version = 9
        onnx.save(onnx_model, str(args.output))
    onnx.checker.check_model(onnx_model)

    if not args.no_simplify:
        try:
            import onnxsim

            onnx_model, check = onnxsim.simplify(onnx_model)
            if check:
                onnx.save(onnx_model, str(args.output))
                print("Applied onnx-simplifier successfully.")
            else:
                print("Warning: onnx-simplifier check failed; keeping unsimplified ONNX.")
        except ImportError:
            print("onnxsim not installed; skipping simplification.")

    # Verify numerical parity between PyTorch and ONNX Runtime
    with torch.no_grad():
        pt_out = wrapper(dummy).numpy()

    sess = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"input": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    size_kb = args.output.stat().st_size / 1024.0
    print(f"Exported {args.output} ({size_kb:.1f} KB) | PyTorch vs ORT max_diff={max_diff:.2e}")


if __name__ == "__main__":
    main()
