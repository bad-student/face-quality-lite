# face-quality-lite

轻量级开源三模型人脸质量检测与特征提取闭环（Phase 1 · ONNX Runtime 版）：

`YuNet (检测 + 5关键点)` ──► `BlurLightNet (模糊 + 曝光 + 眼部/口鼻遮挡)` + `阴阳脸统计` ──► `ArcFace / MobileFaceNet (256维特征)`

## 1. 目录结构

```text
face-quality-lite/
├── configs/
│   ├── strict_stream.yaml        # 实时视频流抓拍严格阈值（含多帧择优）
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
├── tools/                        # demo / 真实摄像头阈值标定 / 分阶段耗时压测
└── tests/                        # 几何、退化、阴阳脸与 ORT 端到端回归测试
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

# 视频流多帧择优
python tools/demo.py --config configs/strict_stream.yaml --video 0

# 用 200~300 张真实业务摄像头图统计分位数并标定阈值
python tools/calibrate_thresholds.py --config configs/strict_stream.yaml --image-dir path/to/real_samples

# 分阶段耗时压测
python tools/benchmark.py --config configs/loose_static.yaml --image path/to/face.jpg --iters 100
```

### (4) 运行单元测试（无需提前下载真实权重）

```bash
python3 -m unittest discover -s tests -v
```
