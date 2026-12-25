# 质量门控评测与阈值标定指南

本目录提供零侵入、轻量化（测试集总计约 70 MB）的质量评测闭环，用于验证 `BlurLightNet`（`blur` / `light` / `occ_eye` / `occ_mouth`）+ 阴阳脸统计（`yinyang`）在**未见过的真实数据与独立物理退化**下的可靠性，并标定上线 YAML 阈值。

---

## 1. 两步快速开始

### 第一步：按需拉取公开测试数据（约 70 MB）

无需安装 PyTorch 或 `datasets`（拉取 HF 图片集与绘制 PNG 曲线图需安装 `pip install Pillow matplotlib`，或 `pip install -e ".[eval]"`）：

```bash
# 拉取全部三组轻量测试集到 data/eval/
python3 tools/download_eval_data.py --target all

# 若已安装 datasets 且使用国内镜像站，也可加 HF_ENDPOINT 加速：
HF_ENDPOINT=https://hf-mirror.com python3 tools/download_eval_data.py --target celebahq real_attrs
```

拉取到 `data/eval/` 的内容：
1. `celebahq_clean/`（默认 300 张，~15 MB）：训练未见过的 CelebA-HQ 高清正脸底图；
2. `real_attrs/`（~260 张，~12 MB）：真人实拍分类样本（`good/`、`eyeglasses_clear/` 普通透明近视镜、`bad_blur/` 真实模糊、`sunglasses/` 真墨镜、`with_mask/` 真口罩）；
3. `xqlfw/`（6,000 对，~58 MB）：XQLFW 真实跨质量人脸识别配对集。

### 第二步：一条命令跑完评测并出图

```bash
python3 tools/run_eval.py \
  --config configs/strict_stream.yaml \
  --compare-config configs/loose_static.yaml \
  --out-dir outputs/eval_report
```

输出产物（位于 `outputs/eval_report/`）：
- `eval_report.md`：一页纸体检报告（含抗误杀表、9 项退化单调性、识别错误率降幅与 YAML 推荐阈值）；
- `edc_curve.png`：开启门控前后的人脸识别错误率（FNMR）对比曲线及硬门控实际工作点；
- `sweep_curves.png`：各物理退化强度下的分数分位带与拦截率曲线；
- `contact_sheet.jpg`：**“被拦截样本 vs 踩线放行样本”九宫格实拍抽检大图**（每张图下方印有实测分数）。

---

## 2. 用自家业务注册照一键定阈值（无需写 CSV）

收集几百张现场摄像头注册照片，直接按文件夹分类摆放（名称包含对应关键词即可自动识别）：

```text
my_field_photos/
├── good/               # 应放行的合格注册照
├── eyeglasses_clear/   # 应放行的普通透明近视眼镜照（可选）
├── bad_blur/           # 应拦截的模糊照
├── bad_light/          # 应拦截的过暗/过曝照
├── sunglasses/         # 应拦截的墨镜/挡眼照
├── with_mask/          # 应拦截的口罩/捂嘴照
└── bad_yinyang/        # 应拦截的强侧光阴阳脸照
```

运行：

```bash
python3 tools/run_eval.py \
  --config configs/strict_stream.yaml \
  --labeled-dir my_field_photos \
  --out-dir outputs/field_calibration
```

报告 `outputs/field_calibration/eval_report.md` 会直接输出：
1. 当前配置的**好图误拒率（FRR）**、**普通近视镜放行率**与各坏图类别的**拦截率**；
2. 按单项好图误拒率 `FRR ≤ 1% / 2% / 5%` 自动解算出的阈值表与 **`quality:` YAML 推荐配置块**（`max_occ_eye` 会自动兼顾 `eyeglasses_clear/` 样本）；
3. `contact_sheet.jpg` 方便肉眼复核所有被拒照片与踩线通过照片。

---

## 3. 报告核心指标怎么看？

| 指标 | 期望表现 | 说明 |
|---|---|---|
| 抗误杀（原图 / 噪点 / `JPEG Q=50` / 偏色） | 误拒率 **≤ 3%~5%** | 证明模型不会把传感器噪点或正常压缩当成模糊误杀 |
| 普通透明近视镜（`eyeglasses_clear`） | 放行率 **≥ 90%** | 注：公开集 CelebA 的 `Eyeglasses` 标签混有少量深色太阳镜，自有纯近视镜集应 ≥ 95% |
| 物理退化 `Spearman` 单调性 | **≥ 0.80** | 退化越重，对应风险分稳定单调升高，说明未过拟合训练合成器 |
| 识别错误率实战（EDC） | 硬门控工作点位于虚线下方，`pAUC_norm < 1.0` | `1.0` 代表随机瞎拒；数值越小、工作点越低，说明质量门控越有效帮 ArcFace 减少了认错人 |
