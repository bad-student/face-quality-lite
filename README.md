# face-quality-lite

轻量级开源三模型人脸质量检测与特征提取闭环（Phase 1 · ONNX Runtime 版）：

`YuNet (检测 + 5关键点)` ──► `BlurLightNet (模糊 + 曝光 + 眼部/口鼻遮挡)` + `阴阳脸统计` ──► `ArcFace / MobileFaceNet (512维特征)`

## 1. 目录结构

```text
face-quality-lite/
├── configs/
│   ├── strict_stream.yaml        # 严格质量阈值（高标准底库注册）
│   └── loose_static.yaml         # 静态存量图/证件照宽松阈值（含方向纠偏）
├── weights/                      # 放置 3 个静态 ONNX 权重（见 weights/README.md）
├── train/blurlight/              # Stage 2A 自训与导出（纯 3x3 Conv + 7x7 GDConv + 遮挡头）
│   ├── prepare_ffhq.py           # 离线 YuNet 对齐 FFHQ-256 -> 112x112 干净底图
│   ├── degradations.py           # 纯 OpenCV+NumPy 退化引擎（模糊/噪点/曝光/口罩/墨镜）
│   ├── model.py                  # BlurLightNet 定义（~0.223M 参数）
│   ├── dataset.py                # 在线合成数据集
│   ├── train.py                  # 单卡 PyTorch 训练脚本
│   └── export_onnx.py            # 导出静态 logits ONNX + ORT 精度校验
├── python/face_pipeline/         # ONNX Runtime 推理 SDK（零 PyTorch 依赖）
├── evaluation/                   # 质量门控跨库评测、物理退化与 EDC/阈值标定模块
├── docs/                         # 质量评测与阈值标定指南
├── tools/                        # demo / 真实摄像头阈值标定 / 压测 / 一键评测
└── tests/                        # 几何、退化、阴阳脸、评测与 ORT 端到端回归测试
```

## 2. 快速上手

### (1) 安装推理依赖

```bash
pip install -r requirements.txt
```

### (2) 训练并导出 `BlurLightNet`（需要 PyTorch，见 `requirements-train.txt`）

```bash
# 1. 下载 YuNet 官方 MIT 权重（见 weights/README.md）
# 2. 离线对齐 FFHQ-256（或其他高清正脸底图）到 112x112
python -m train.blurlight.prepare_ffhq \
  --src-dir data/ffhq256 \
  --dst-dir data/ffhq_aligned_112 \
  --yunet weights/yunet_320x320.onnx

# 3. 训练 BlurLightNet（含 blur / light / occ_eye / occ_mouth）
python -m train.blurlight.train \
  --data-dir data/ffhq_aligned_112 \
  --save-dir checkpoints/blurlight \
  --epochs 35 --batch-size 256

# 4. 导出静态 ONNX（线性 logits，CPU FP32 Sigmoid）
python -m train.blurlight.export_onnx \
  --ckpt checkpoints/blurlight/best.pth \
  --output weights/blurlight_112x112.onnx
```

### (3) 运行推理、真实图阈值标定与压测

```bash
# 单图 / 目录推理
python tools/demo.py --config configs/loose_static.yaml --input path/to/image.jpg

# 用 200~300 张真实业务图统计分位数并标定阈值
python tools/calibrate_thresholds.py --config configs/loose_static.yaml --image-dir path/to/real_samples

# 分阶段耗时压测
python tools/benchmark.py --config configs/loose_static.yaml --image path/to/face.jpg --iters 100
```

### (4) 运行单元测试（无需提前下载真实权重）

```bash
python3 -m unittest discover -s tests -v
```

### (5) 质量门控跨库评测与阈值标定

支持跨库物理退化抗误杀体检、XQLFW 真图识别错误率（EDC）验证、真人眼镜/口罩专项评测与肉眼抽检九宫格拼图（详见 `docs/EVALUATION.md`）：

```bash
# 0. 安装评测可选依赖（用于拉取 HF 图片集与绘制曲线图）
pip install Pillow matplotlib

# 1. 拉取约 70MB 公开评测集（CelebA-HQ 子集 + 真人眼镜/口罩/模糊小集 + XQLFW）
python3 tools/download_eval_data.py --target all

# 2. 一键运行评测并生成 outputs/eval_report/eval_report.md 与 contact_sheet.jpg
python3 tools/run_eval.py --config configs/strict_stream.yaml --compare-config configs/loose_static.yaml
```
