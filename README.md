# Project 1：用 NumPy 复现 OpenCLIP ViT-B-32 图像编码器

本项目只使用 NumPy 实现 OpenCLIP **ViT-B-32** 图像塔的前向计算：把 `[B,3,224,224]` 的预处理图像编码成每张图一行的 `[B,512]` 单位向量输出 token。模型参数由课程提供，**不涉及任何训练或参数更新**。完成的编码器可直接作为期末项目 `szu_python_openclip` 的图像塔复用。

## 1. 功能

| 阶段 | 输入 | 输出 | 说明 |
| --- | --- | --- | --- |
| 预处理（课程提供） | 任意尺寸图像文件 | `[B,3,224,224]` float32 | 短边双三次缩放 + 中心裁剪 + CLIP 均值方差归一化 |
| Patch 切分 `patchify` | `[B,3,224,224]` | `[B,49,3072]` | 7×7 个 32×32 patch，按 C,H,W 展平，行优先排列 |
| 嵌入 `embed` | `[B,49,3072]` | `[B,50,768]` | 无偏置 patch 投影 + CLS 拼接 + 可学习位置编码 |
| 12 个 Transformer 块 | `[B,50,768]` | `[B,50,768]` | Pre-Norm、12 头自注意力、GELU MLP、两条残差 |
| 输出头 `__call__` | `[B,50,768]` | `[B,512]` | 取 CLS、post-Norm、`visual.proj` 投影、单位化 |

内部 token 序列为 50 行（1 个 CLS + 49 个 patch），输出 token 指最终 512 维那一行。

## 2. 目录结构

```
project1-numpy-encoder/
├── image_encoder.py        # 唯一需要补全的文件（TODO-01 ~ TODO-06 已完成）
├── helpers.py              # 提供的 LayerNorm / 精确 GELU / softmax / 单位化
├── preprocess_image.py     # 提供的缩放、裁剪与归一化
├── runtime.py              # 权重与图像加载
├── run.py                  # 命令行：图像 -> 输出 token
├── check.py                # 分阶段数值检查（对照独立 FP32 参考）
├── transformer_steps.py    # 讲义的迷你计算示例（3 token / 4 特征）
├── config.json             # 固定 checkpoint 的结构参数
├── requirements.txt        # 依赖清单
├── assets/
│   ├── images/             # 10 张本地图像
│   ├── images.json         # 图像 ID、SHA-256 与来源
│   └── manifest.json       # 参考输出指纹
├── results/
│   ├── stage_errors.csv    # 分阶段误差与耗时
│   ├── summary.json        # 检索、范数、变异测试汇总
│   ├── output_tokens.npz   # 10 张图的输出 token（证据产物）
│   └── figures/evidence.png # 报告用双联图（误差 + 相似度）
├── tools/evidence.py       # 一键复现上述证据
└── weights/                # 放置 image_encoder.npz（体积大，未纳入版本库）
```

## 3. 环境与依赖

- Python 3.9+（本机验证：Python 3.13.14，NumPy 2.5.5）
- 依赖见 `requirements.txt`：`numpy>=1.24,<3`、`Pillow>=9.2,<13`、`imageio>=2.31,<3`
- 仅用 CPU；不需要 GPU、PyTorch、OpenCLIP 包或网络

```bash
python -m pip install -r requirements.txt
```

## 4. 数据与权重获取方法

为遵守课程要求（不重复提交大体积参数与参考数据），以下两个文件**不在版本库中**，需从课程附件 `project1-学生版.zip` 取回并放到指定位置：

| 文件 | 放置路径 | 体积 | 用途 |
| --- | --- | --- | --- |
| `weights/image_encoder.npz` | `weights/` | 约 311 MB | 152 个视觉张量 |
| `assets/reference_outputs.npz` | `assets/` | 约 7.3 MB | 独立 FP32 参考输出（仅 `check.py` 读取） |

10 张图像与元数据已包含在仓库内（约 0.8 MB），来源见 `assets/images.json`。

## 5. 运行与验证

```bash
# 分阶段检查；全部 PASS 即实现正确
python check.py --stage all

# 单阶段调试（实现顺序）
python check.py --stage patches
python check.py --stage tokens
python check.py --stage block0
python check.py --stage last_tokens
python check.py --stage output
python check.py --stage batch

# 生成输出 token
python run.py --output output_tokens.npz
python run.py --images path/to/a.jpg path/to/b.png --output my_tokens.npz

# 复现报告中的表格与图 1
python tools/evidence.py
```

判定标准：形状一致、全为有限 float32、`|actual-reference| <= atol + rtol*|reference|`。输出 token 容差 `atol=2e-5, rtol=2e-4`，内部 token 容差 `atol=2e-4, rtol=2e-4`，预处理 `atol=2e-6`。

### 本机结果（10 张图，Python 3.13 / NumPy 2.5.5）

| 阶段 | 形状 | max abs | mean abs | 结论 |
| --- | --- | --- | --- | --- |
| preprocess | 10×3×224×224 | 0.000e+00 | 0.000e+00 | PASS |
| patches | 2×49×3072 | 0.000e+00 | 0.000e+00 | PASS |
| tokens | 2×50×768 | 4.005e-05 | 1.289e-06 | PASS |
| block0 | 2×50×768 | 7.063e-06 | 3.250e-07 | PASS |
| last_tokens | 2×50×768 | 4.768e-05 | 2.696e-06 | PASS |
| output | 10×512 | 5.439e-07 | 8.311e-08 | PASS |
| batch（乱序+重复） | 3×512 | 4.619e-07 | 7.632e-08 | PASS |

输出向量范数为 1.000000，10 张图余弦最近邻自匹配 10/10；单张图前向约 0.42 s（CPU）。

## 6. 关键实现约定

1. Patch 为 32×32，224/32 = 7，故 49 个 patch；patch 内按 C,H,W 展平。
2. Patch 投影**无偏置**，且使用 `patch_weight.T`。
3. 注意力与 MLP 的线性权重存储为 `[out,in]`，因此乘 `weight.T`。
4. `visual.proj` 已是 `[in,out] = [768,512]`，**不要再转置**。
5. 使用提供的精确 GELU 与 `eps=1e-5`；无 LayerScale。
6. 多头拆分 `[B,N,D] -> [B,H,N,D/H]`，合并时必须先转置回 `[B,N,H,D/H]` 再 reshape。

## 7. 说明

`check.py`、`runtime.py`、`run.py`、`helpers.py`、`preprocess_image.py` 及 `assets/` 中的图像、元数据由课程提供，未作修改；本人完成的是 `image_encoder.py` 中 TODO-01 至 TODO-06 的实现，以及 `tools/evidence.py`、`results/` 与实验报告。参考数组只在 `check.py` 与 `tools/evidence.py` 中用于比对，**编码器从不读取参考文件**。
