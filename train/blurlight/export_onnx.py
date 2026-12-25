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
import inspect
from pathlib import Path
from typing import Tuple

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


class _SplitHeadsWrapper(nn.Module):
    """Export regression logits [1, 2] and occlusion logits [1, 2] as separate tensors.

    Recommended for per-tensor INT8 NPU quantization so wide binary occlusion logits
    ([-16, +16]) do not compress the quantization precision of light_logit ([-1.5, +1.5]).
    """

    def __init__(self, model: BlurLightNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.model.forward_logits(x)
        return logits[:, :2], logits[:, 2:4]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export BlurLightNet to static ONNX")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to best.pth")
    parser.add_argument("--output", type=Path, default=Path("weights/blurlight_112x112.onnx"))
    parser.add_argument("--opset", type=int, default=12)
    parser.add_argument(
        "--split-heads",
        action="store_true",
        help="Export reg_logits [1,2] and occ_logits [1,2] separately for INT8 quantization",
    )
    parser.add_argument("--no-simplify", action="store_true")
    args = parser.parse_args()

    model = BlurLightNet()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()

    wrapper: nn.Module = _SplitHeadsWrapper(model).eval() if args.split_heads else _LogitsWrapper(model).eval()
    output_names = ["reg_logits", "occ_logits"] if args.split_heads else ["logits"]
    dummy = torch.randn(1, 3, 112, 112, dtype=torch.float32)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = dict(
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=output_names,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(wrapper, dummy, str(args.output), **export_kwargs)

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
                if onnx_model.ir_version > 9:
                    onnx_model.ir_version = 9
                onnx.checker.check_model(onnx_model)
                onnx.save(onnx_model, str(args.output))
                print("Applied onnx-simplifier successfully.")
            else:
                print("Warning: onnx-simplifier check failed; keeping unsimplified ONNX.")
        except ImportError:
            print("onnxsim not installed; skipping simplification.")

    # Verify numerical parity between PyTorch and ONNX Runtime
    with torch.no_grad():
        pt_raw = wrapper(dummy)
        pt_list = [t.numpy() for t in pt_raw] if isinstance(pt_raw, tuple) else [pt_raw.numpy()]

    sess = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    ort_list = sess.run(None, {"input": dummy.numpy()})
    max_diff = max(float(np.max(np.abs(p - o))) for p, o in zip(pt_list, ort_list))
    size_kb = args.output.stat().st_size / 1024.0
    print(f"Exported {args.output} ({size_kb:.1f} KB, outputs={output_names}) | PyTorch vs ORT max_diff={max_diff:.2e}")


if __name__ == "__main__":
    main()
