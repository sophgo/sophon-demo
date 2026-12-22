[简体中文](./README.md) | [English](./README_EN.md)

# TTM

## 目录

- [TTM](#ttm)
  - [1. 简介](#1-简介)
  - [2. 特性](#2-特性)
    - [2.1 目录结构](#21-目录结构)
    - [2.2 SDK特性](#22-sdk特性)
  - [3. 数据准备与模型编译](#3-数据准备与模型编译)
    - [3.1 环境准备](#31-环境准备)
    - [3.2 下载模型、源码与数据](#32-下载模型源码与数据)
    - [3.3 准备评测窗口](#33-准备评测窗口)
    - [3.4 导出 ONNX](#34-导出-onnx)
    - [3.5 编译 BModel](#35-编译-bmodel)
  - [4. 例程测试](#4-例程测试)
    - [4.1 Python 例程](#41-python-例程)
    - [4.2 C++ 例程](#42-c-例程)
  - [5. 精度测试](#5-精度测试)
  - [6. 性能测试](#6-性能测试)
  - [7. 支持矩阵与验证状态](#7-支持矩阵与验证状态)
  - [8. FAQ](#8-faq)
  - [9. 参考](#9-参考)

## 1. 简介

**TTM R3**（TinyTimeMixer R3）是 IBM Granite 系列的轻量零样本时间序列预测模型，约 1.41M 参数。官方默认配置 `512-30-dec-90-r3` 接收 512 个历史观测，直接输出未来 30 个点的点预测和 9 个分位数（0.1–0.9），无需训练或微调。模型采用“趋势 + 残差”分解结构：轻量趋势分支建模长期走势，残差分支建模局部波动，最后按方差方式合并分位数。

本例程对官方 Apache-2.0 权重 [ibm-granite/granite-timeseries-ttm-r3](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r3) 进行移植，在 SOPHON CV186X（SE9-8 / CV186AH）、BM1688（SE9-16）和 BM1684X（SE7）上进行 Python 和 C++ 推理测试。部署采用 **host/device 拆分架构**：归一化、LOWESS-like 分解、分位数合并与反归一化在主机用官方 PyTorch 执行（`tools/ttm_host_prepost.py`，与官方 eager 逐位一致），设备 BModel 只跑趋势/残差两个预测器。拆分的原因是 LOWESS 的 Tukey 硬选择器在重 mask 窗口上对 ~1e-6 的归约顺序差极端敏感（详见 `docs/test_report.md` BUG-015）；此外已完成官方 GIFT-Eval 协议 97 配置全量评测，见 [docs/gift_eval_full.md](./docs/gift_eval_full.md)。

**模型信息：**

- 输入（设备图）：`scaled [1,512,1]`、`residual [1,90,1]`，FP32，主机预处理后的缩放空间张量
- 预处理（主机，官方 PyTorch）：masked std 归一化 → robust LOWESS-like 分解 → 取末 90 点残差
- 输出（设备图）：`trend_quantile [1,9,30,1]`、`resid_quantile [1,9,30,1]` 两路分位数（0.1…0.9）；点预测严格等于分位数第 4 行（median），主机切片
- 后处理（主机）：分位数按 `combine_quantiles_fast` 合并 → 反归一化
- 参数量：1,414,514；模型 revision：`ea17cfd2e3edcaea21eb8dcecd18bf88971482fa`
- 官方前向实现：`granite-tsfm` 的 `TinyTimeMixerForDecomposedPrediction`，commit `9784d87c6336f43350926bc5672ebc32a8bb8b2b`

> 注意：请勿使用 `ibm-research/ttm-r3`，该仓库为非商业许可（CC-BY-NC-SA）；本例程只使用 Apache-2.0 的 `ibm-granite/granite-timeseries-ttm-r3`。

## 2. 特性

### 2.1 目录结构

```text
TTM/
├── README.md / README_EN.md          # 中英文例程说明
├── model_info.json                   # 模型与移植信息
├── docs/
│   ├── requirements.md               # 需求与验收边界
│   ├── design.md                     # 方案、导出/转换细节
│   ├── test_report.md                # 测试记录
│   ├── gift_eval_full.md             # 官方协议 97 配置全量评测记录
│   └── porting_template_filled.md    # 模型移植模板（TTM 填写结果）
├── python/
│   ├── ttm_sail.py                   # SAIL 例程
│   └── README.md / README_EN.md
├── cpp/
│   ├── ttm_bmrt/
│   │   ├── main.cpp / ttm.cpp / ttm.hpp
│   │   ├── bm_wrapper.hpp / npy.hpp
│   │   └── CMakeLists.txt
│   └── README.md / README_EN.md
├── scripts/
│   ├── download.sh                   # 下载预编译产物（dfss）与官方源（可选）
│   ├── gen_fp32bmodel_mlir.sh
│   └── gen_fp16bmodel_mlir.sh
├── tools/
│   ├── export_onnx.py                # 官方权重 → 静态 ONNX（--split 为部署图）
│   ├── prepare_tpu_onnx.py           # ONNX → TPU-MLIR 友好图
│   ├── ttm_host_prepost.py           # 主机预处理/后处理（scaler + LOWESS + 合并）
│   ├── prepare_gift_data.py          # GIFT-Eval → 评测窗口
│   ├── gen_test_inputs.py            # 窗口 NPZ → 每窗口 .npy（--split 输出拆分输入）
│   ├── eval_baseline.py              # 官方 PyTorch 基线
│   ├── check_wrapper.py              # wrapper 与官方 eager 对齐
│   ├── compare_onnx.py               # ONNX vs PyTorch 基线
│   ├── eval_metrics.py               # MSE/MAE/RMSE/wql 与对齐
│   └── requirements_model.txt        # 主机导出环境
├── models/                           # 预编译/导出/编译产物（不提交）
└── datasets/                         # 评测窗口与基线（不提交）
```

### 2.2 SDK特性

- 支持 CV186X（SE9-8 / CV186AH SoC，SDK 2.2.0）、BM1688（SE9-16 SoC，SDK 2.2.0）与 BM1684X（SE7 SoC，SDK 26.03.01），TPU-MLIR 1.30.2 实测编译
- 支持 FP32 / FP16 BModel 编译
- 支持 Python（SAIL）与 C++（BMRT）推理，两端输入输出契约与计时口径一致
- 只依赖 `bm_wrapper.hpp` 数值张量路径，不使用 `bmnn_utils.h`、BMCV、OpenCV、FFmpeg
- 静态 shape：固定 1 batch、2 输入（512 + 90）→ 2 输出（9×30 分位数 ×2）

## 3. 数据准备与模型编译

### 3.1 环境准备

本例程包含主机侧（导出/预处理/后处理）与设备侧（推理）两部分：

- **主机侧转换与导出环境**：Python 3.10，安装 `tools/requirements_model.txt`（torch 2.14.1+cpu、transformers 4.51.1、datasets、onnx 1.23.2、onnxruntime 1.23.2、onnxsim 0.7.3 等），以及 `huggingface_hub`、`git`：

```bash
pip3 install -r tools/requirements_model.txt
pip3 install huggingface_hub
```

- **BModel 编译环境**：TPU-MLIR 1.30.2（参考 [TPU-MLIR 环境搭建](../../docs/Environment_Install_Guide.md#1-tpu-mlir环境搭建)），在 TPU-MLIR 环境中执行 `scripts/gen_*bmodel_mlir.sh`。
- **设备侧环境**：SoC 设备刷机后 `/opt/sophon/` 已预装 libsophon；Python 例程还需要与固件匹配的 sophon-sail（见 [python/README.md](./python/README.md)）；C++ 例程交叉编译见 [cpp/README.md](./cpp/README.md)。运行时如提示找不到 libbmlib 可设置：

```bash
export LD_LIBRARY_PATH=/opt/sophon/libsophon-current/lib:$LD_LIBRARY_PATH
```

### 3.2 下载模型、源码与数据

本例程提供两条路径：**直接使用预编译产物**（推荐，只需下载即可运行 §4–§6）与**从官方源自行导出/编译**（需要复现 ONNX/BModel 编译时使用）。

**路径一：使用提供的模型与数据（dfss）**

```bash
chmod -R +x scripts/
./scripts/download.sh
```

脚本从 Sophgo dfss（`open@sophgo.com:sophon-demo/TTM/`）下载并解压以下预编译产物（不带参数时全部下载，已存在的目录自动跳过）：

| 内容 | 选项 | 解压位置 |
|---|---|---|
| CV186X BModel（FP32/FP16） | `--CV186X` | `models/CV186X/ttm_r3_cv186x_{fp32,fp16}_1b.bmodel` |
| BM1688 BModel（FP32/FP16） | `--BM1688` | `models/BM1688/ttm_r3_bm1688_{fp32,fp16}_1b.bmodel` |
| BM1684X BModel（FP32/FP16） | `--BM1684X` | `models/BM1684X/ttm_r3_bm1684x_{fp32,fp16}_1b.bmodel` |
| 导出的 ONNX 图 | `--onnx` | `models/onnx/ttm_r3.onnx`、`ttm_r3_tpu.onnx` |
| 评测窗口与设备输入 | `--dataset` | `datasets/test/`（64 窗拆分输入 + loc/scale）、`datasets/windows/`（GIFT-Eval 窗口） |
| 冻结的 PyTorch 基线 | `--baseline` | `datasets/baseline/predictions_tail.npz`（及 `.meta.json`） |

下载后可直接跳到 [§4 例程测试](#4-例程测试)：`datasets/test` 已包含 §3.3 生成的设备输入，`models/CV186X` 等已包含 §3.5 编译的 BModel。

**路径二：从官方源自行导出与编译**

```bash
./scripts/download.sh --source
```

脚本从官方发布获取并固定版本：

| 内容 | 位置 | 版本 |
|---|---|---|
| 模型权重 | `models/origin/granite-timeseries-ttm-r3` | `ea17cfd2…` |
| 官方模型源码 | `models/origin/granite-tsfm/source` | `9784d87c…` |
| GIFT-Eval 数据 | `datasets/gift_eval/{electricity,solar}/H` | `30841734…` |

随后依次执行 §3.3 准备评测窗口、§3.4 导出 ONNX、§3.5 编译 BModel。若只需自行编译而数据仍用 dfss 版本，可组合参数，如 `./scripts/download.sh --source --dataset --baseline`；`--all` 等价于全部下载（预编译产物 + 官方源）。

### 3.3 准备评测窗口

> 已执行 `./scripts/download.sh`（含 `--dataset`）时，`datasets/test` 与 `datasets/windows` 已就绪，可跳过本节。

精度测试使用官方仓库默认的 evaluation 数据集 Salesforce **GIFT-Eval**。每条序列取末尾 542 点：前 512 点为输入，后 30 点为真值。官方 `test_data` 同样从序列尾部生成测试实例，但完整榜单会按任务使用不同 horizon；本例程固定采用模型默认的 30 点预测长度，因此属于固定 horizon 的真实数据评测，不等价于完整 97 任务榜单（97 配置全量结果见 [docs/gift_eval_full.md](./docs/gift_eval_full.md)）：

```bash
python3 tools/prepare_gift_data.py --spec electricity:H --spec solar:H \
    --out_dir datasets/windows
```

每个 `--spec` 默认输出 32 个窗口（`--test_num` 可调），窗口索引、偏移和 split 记录在 `metadata.json`。

**生成设备例程输入（拆分架构）**：窗口先在主机做 masked std 归一化 + LOWESS 分解（官方 PyTorch，逐窗口 batch=1 执行），输出每窗口两个 `.npy`（scaled/residual）：

```bash
python3 tools/gen_test_inputs.py --windows datasets/windows/electricity_H.npz \
    --out_dir datasets/test --split \
    --model_dir models/origin/granite-timeseries-ttm-r3 \
    --source_dir models/origin/granite-tsfm/source
python3 tools/gen_test_inputs.py --windows datasets/windows/solar_H.npz \
    --out_dir datasets/test --split \
    --model_dir models/origin/granite-timeseries-ttm-r3 \
    --source_dir models/origin/granite-tsfm/source
```

> 预处理必须逐窗口执行（`HostPrePost.preprocess` 内部已如此实现）：批量 conv1d 的归约顺序与 batch=1 不同，会在 MAD 塌缩窗口翻转 Tukey 硬选择器（BUG-017）。

### 3.4 导出 ONNX

> 已执行 `./scripts/download.sh`（含 `--onnx`）时，`models/onnx/ttm_r3.onnx` 与 `ttm_r3_tpu.onnx` 已就绪，可跳过本节。

```bash
python3 tools/export_onnx.py --split \
    --model_dir models/origin/granite-timeseries-ttm-r3 \
    --output models/onnx/ttm_r3.onnx
python3 tools/prepare_tpu_onnx.py --split \
    --onnx models/onnx/ttm_r3.onnx \
    --output models/onnx/ttm_r3_tpu.onnx
```

- `export_onnx.py --split` 复刻官方 `_forward_decomposed`，只导出两个 forecaster（输入 scaled/residual，输出两路 quantile），opset 18 静态图，`onnx.checker` 校验通过。
- `prepare_tpu_onnx.py --split` 做语义不变的机械重写（ReduceMean 属性化、CastLike→Cast、常量折叠；非末轴 TopK 显式转置只对含 TopK 的全图生效，拆分图无 TopK 节点，该步为空操作），输出 opset 17 / IR 9 的部署图。细节见 [docs/design.md](./docs/design.md)。
- 拆分图上 point 输出严格等于该路 quantile 的第 4 行（median），因此不导出单独的 point 张量。

### 3.5 编译 BModel

> 已执行 `./scripts/download.sh`（含对应芯片选项）时，`models/CV186X/`、`models/BM1688/` 或 `models/BM1684X/` 下已有预编译 BModel，可跳过本节。

在 TPU-MLIR 环境中（脚本第一个参数 `target` 可选 `cv186x`、`bm1688` 或 `bm1684x`）：

```bash
cd scripts
./gen_fp32bmodel_mlir.sh cv186x
./gen_fp16bmodel_mlir.sh cv186x
./gen_fp32bmodel_mlir.sh bm1688     # SE9-16 (BM1688)
./gen_fp16bmodel_mlir.sh bm1688
./gen_fp32bmodel_mlir.sh bm1684x    # SE7 (BM1684X)
./gen_fp16bmodel_mlir.sh bm1684x
```

产物位于 `models/CV186X/`、`models/BM1688/` 或 `models/BM1684X/`，文件名为 `ttm_r3_<chip>_<prec>_1b.bmodel`（如 `ttm_r3_cv186x_fp32_1b.bmodel`、`ttm_r3_bm1688_fp32_1b.bmodel`）。

两种精度均无需量化表（LOWESS/scaler 已移出图，拆分图不需要 calibration / qtable）。

## 4. 例程测试

### 4.1 Python 例程

环境与参数说明见 [python/README.md](./python/README.md)。

```bash
python3 python/ttm_sail.py \
    --bmodel models/CV186X/ttm_r3_cv186x_fp32_1b.bmodel \
    --input datasets/test \
    --output_dir results
```

每个输入窗口输出 `<name>_trend_quantile.npy [9,30,1]` 和 `<name>_resid_quantile.npy [9,30,1]`，并打印预处理、推理、后处理、总计耗时和 windows/s。

### 4.2 C++ 例程

编译与部署说明见 [cpp/README.md](./cpp/README.md)。

```bash
cd cpp/ttm_bmrt
cmake -S . -B build -DTARGET_ARCH=soc -DSDK=<se9-soc-sdk路径>
cmake --build build -j
./ttm.soc --bmodel=../../models/CV186X/ttm_r3_cv186x_fp32_1b.bmodel \
    --input=../../datasets/test --output_dir=./results
```

C++ 例程的输入、预热次数、计时分段和 summary 格式与 Python 完全一致，可以直接对比 `results/` 下的同名 NPY。

> 注意：两端例程的输入是主机预处理后的拆分窗口（§3.3 的 `--split` 产物），不是原始观测；点预测与最终分位数由 `tools/ttm_host_prepost.py` 在主机合并。拆分图例程（`ttm_sail.py` 1.1.0 / `ttm.soc`）已完成 SE9-8 (CV186X)、SE9-16 (BM1688) 与 SE7 (BM1684X) 设备复测（2026-11-13 / 2026-11-16 / 2026-11-17，64 窗 × 两精度）：双端输出逐元素一致（`max_abs = 0`），实测数据见 §5/§6 与 [docs/test_report.md](./docs/test_report.md) §3.6–§3.8。

## 5. 精度测试

设备 BModel 输出的是 scaled 空间的两路分位数；端到端任务指标（原始量纲）由 `tools/ttm_host_prepost.py` 在主机合并后计算。**拆分图（当前交付架构）**的 GIFT-Eval 全量实测（97 配置 × fp32/fp16）见 [docs/gift_eval_full.md](./docs/gift_eval_full.md)：设备 FP32 与官方 PyTorch 参考 MASE 相对偏差 ≤2.3e-4（全部 12 项指标相对偏差 ≤3.2e-4）；FP16 90/97 配置与 FP32 的 MASE 差 <1%，其余 7 个中 6 个为 1.0–2.7% 的递推配置，最大为 30 步递推的 `bizitobs_application/10S/long`（+15.0%）。

```bash
# 拆分图输出：用 gen_test_inputs.py --split 生成的 loc/scale 在主机合并后评分
# （loc/scale 在 gen_test_inputs.py 的 --out_dir 下，如 datasets/test/<tag>_loc.npy；
#  不传 --loc/--scale 时默认找 --windows 同目录，找不到会提示）
python3 tools/eval_metrics.py \
    --windows datasets/windows/electricity_H.npz \
    --pred results \
    --loc datasets/test/electricity_H_loc.npy \
    --scale datasets/test/electricity_H_scale.npy

# 与冻结基线比较（可选 --reference；reference NPZ 带 .meta.json 时会自动按数据集筛选窗口）
python3 tools/eval_metrics.py \
    --windows datasets/windows/electricity_H.npz \
    --pred results \
    --loc datasets/test/electricity_H_loc.npy \
    --scale datasets/test/electricity_H_scale.npy \
    --reference datasets/baseline/predictions_tail.npz
```

指标：

- 点预测：MSE、MAE、RMSE
- 分位数：weighted quantile loss `mean_q(2·Σpinball_q/Σ|target|)`（9 个分位数各算一次加权和损失后取平均，与 gluonts 的 `MeanWeightedSumQuantileLoss` 一致）
- 对齐：`--reference` 时输出 max abs error 与 cosine similarity；NaN/Inf 直接报错
- 单调性：默认统计并报告非单调窗口数，加 `--strict-monotonic` 时遇到非单调即报错退出

主机拆分图 ONNX（FP32，ORT）在 64 个官方测试窗口上的参考结果（主机预处理 + 合并 + 反归一化）：

| 数据集 | 窗口 | MSE | MAE | RMSE | wql |
|---|---|---|---|---|---|
| electricity/H | 32 | 6491.20 | 47.28 | 59.86 | 0.11757 |
| solar/H | 32 | 1086.03 | 15.43 | 28.88 | 2.18054 |

SE9-8 实机任务指标（64 个窗口，设备 quantile 输出经主机合并后计算，C++ 与 Python 输出逐元素完全一致）：

| 精度 | 数据集 | MSE | MAE | RMSE | wql |
|---|---|---|---|---|---|
| FP32 | electricity/H | 6491.20 | 47.28 | 59.86 | 0.11757 |
| FP32 | solar/H | 1086.03 | 15.43 | 28.88 | 2.18054 |
| FP16 | electricity/H | 6490.24 | 47.27 | 59.85 | 0.11755 |
| FP16 | solar/H | 1086.01 | 15.42 | 28.88 | 2.18018 |

说明：

- FP32/FP16 的 Python 与 C++ 输出逐元素完全一致（`max_abs = 0`）。

拆分图例程（当前交付架构）SE9-8 设备复测（64 窗，2026-11-13，设备 quantile 输出经主机合并后对照官方 eager）：

| 精度 | point max_abs | quantile max_abs | point cos_min | 有限性 | 合并分位数单调性 |
|---|---:|---:|---:|---|---|
| FP32 | 4.2725e-04 | 4.8828e-04 | 0.99999981 | 64/64 | 64/64 单调 |
| FP16 | 6.6064e-01 | 1.0824e+00 | 0.99999957 | 64/64 | 64/64 单调 |

拆分图例程 SE9-16 (BM1688) 设备复测（64 窗，2026-11-16，同口径对官方 eager）：

| 精度 | point max_abs | quantile max_abs | point cos_min | 有限性 | 合并分位数单调性 |
|---|---:|---:|---:|---|---|
| FP32 | 4.2725e-04 | 4.8828e-04 | 0.99999981 | 64/64 | 64/64 单调 |
| FP16 | 6.6064e-01 | 1.0824e+00 | 0.99999927 | 64/64 | 64/64 单调 |

BM1688 vs CV186X（C++ 输出直接逐元素比较，128 文件/精度）：

| 精度 | max_abs | cos_min |
|---|---:|---:|
| FP32 | **0.0（逐位相同）** | — |
| FP16 | 0.00888991 | 0.99999006 |

拆分图例程 SE7 (BM1684X) 设备复测（64 窗，2026-11-17，同口径对官方 eager）：

| 精度 | point max_abs | quantile max_abs | point cos_min | 有限性 | 合并分位数单调性 |
|---|---:|---:|---:|---|---|
| FP32 | 4.2720e-04 | 4.8828e-04 | 0.99999984 | 64/64 | 64/64 单调 |
| FP16 | 7.0470e-01 | 1.1130e+00 | 0.99999934 | 64/64 | 64/64 单调 |

BM1684X vs BM1688 / CV186X（C++ 输出逐元素比较，128 文件/精度）：FP32 max_abs 1.5497e-06（cos=1.0）、FP16 3.9063e-03。

- 双端一致性：两精度下 Python 与 C++ 的 `trend_quantile`/`resid_quantile` NPY 均逐元素一致（`max_abs = 0`），CV186X 见 `docs/test_report.md` §3.6、BM1688 见 §3.7、BM1684X 见 §3.8。
- FP32 在 CV186X 与 BM1688 上输出逐位相同，BM1684X 与两者相差 ≤1.5e-06（累加顺序差）；FP16 因各芯片独立编译有小差异，属预期。

## 6. 性能测试

### 6.1 bmrt_test

```bash
bmrt_test --bmodel models/CV186X/ttm_r3_cv186x_fp32_1b.bmodel
```

### 6.2 程序运行性能

Python 与 C++ 例程采用相同口径：预热 5 次不计入，随后对全部窗口统计，输出格式一致：

```text
[ TTM preprocess_time]  loops:   64 avg: x.xxx ms
[ TTM  inference_time]  loops:   64 avg: x.xxx ms
[TTM postprocess_time]  loops:   64 avg: x.xxx ms
[        TTM   total  ]  loops:   64 avg: x.xxx ms
[        TTM    speed  ]  windows/s: xx.xx
```

固定 1 batch，输入 512（scaled）+ 90（residual）→ 2 路 9×30 分位数输出，batch 维不参与摊薄。

SE9-8 实机数据（64 个测试窗口，预热 5 次不计入）：

**拆分图例程（当前交付架构，2026-11-13 实测）**：

| 例程 | 精度 | preprocess | inference | postprocess | total | speed |
|---|---|---:|---:|---:|---:|---:|
| C++ | FP32 | 0.084 ms | 2.898 ms | 0.168 ms | 3.158 ms | 316.645 windows/s |
| C++ | FP16 | 0.084 ms | 1.286 ms | 0.169 ms | 1.548 ms | 646.144 windows/s |
| Python | FP32 | 2.352 ms | 3.299 ms | 0.833 ms | 6.544 ms | 152.80 windows/s |
| Python | FP16 | 2.156 ms | 1.640 ms | 0.766 ms | 4.620 ms | 216.44 windows/s |

**SE9-16 (BM1688) 拆分图例程（2026-11-16 实测，同口径）**：

| 例程 | 精度 | preprocess | inference | postprocess | total | speed |
|---|---|---:|---:|---:|---:|---:|
| C++ | FP32 | 0.099 ms | 2.873 ms | 0.177 ms | 3.157 ms | 316.725 windows/s |
| C++ | FP16 | 0.085 ms | 1.277 ms | 0.168 ms | 1.538 ms | 650.270 windows/s |
| Python | FP32 | 2.132 ms | 3.215 ms | 0.760 ms | 6.164 ms | 162.24 windows/s |
| Python | FP16 | 2.143 ms | 1.657 ms | 0.783 ms | 4.641 ms | 215.48 windows/s |

**SE7 (BM1684X) 拆分图例程（2026-11-17 实测，同口径）**：

| 例程 | 精度 | preprocess | inference | postprocess | total | speed |
|---|---|---:|---:|---:|---:|---:|
| C++ | FP32 | 0.072 ms | 1.784 ms | 0.110 ms | 1.972 ms | 507.062 windows/s |
| C++ | FP16 | 0.070 ms | 1.172 ms | 0.103 ms | 1.351 ms | 740.360 windows/s |
| Python | FP32 | 1.726 ms | 2.040 ms | 0.543 ms | 4.356 ms | 229.56 windows/s |
| Python | FP16 | 1.679 ms | 1.432 ms | 0.528 ms | 3.683 ms | 271.51 windows/s |

`bmrt_test`（单循环，零输入，2026-12-17 在拆分图产物上实测）：

CV186X (SE9-8)：

| 精度 | launch total | npu | cpu |
|---|---:|---:|---:|
| FP32 | 2890 us | 2775 us | 115 us |
| FP16 | 1251 us | 1145 us | 106 us |

BM1688 (SE9-16)：

| 精度 | launch total | npu | cpu |
|---|---:|---:|---:|
| FP32 | 2896 us | 2753 us | 143 us |
| FP16 | 1310 us | 1164 us | 146 us |

BM1684X (SE7)：

| 精度 | launch total | npu | cpu |
|---|---:|---:|---:|
| FP32 | 1943 us | 1797 us | 146 us |
| FP16 | 1324 us | 1198 us | 126 us |

## 7. 支持矩阵与验证状态

| 平台 | 精度 | BModel 编译 | 设备推理 | 说明 |
|---|---|---|---|---|
| CV186X (SE9-8) | FP32 | 已验证 | **已实测通过** | 拆分图，输入输出 float32，例程复测通过 |
| CV186X (SE9-8) | FP16 | 已验证 | **已实测通过** | 拆分图无需量化表，IO float32，例程复测通过 |
| BM1688 (SE9-16) | FP32 | 已验证 | **已实测通过** | 拆分图，输入输出 float32；与 CV186X FP32 输出逐位相同 |
| BM1688 (SE9-16) | FP16 | 已验证 | **已实测通过** | 拆分图无需量化表，IO float32，例程复测通过 |
| BM1684X (SE7) | FP32 | 已验证 | **已实测通过** | 拆分图，输入输出 float32；与 CV186X/BM1688 FP32 输出 max_abs 1.5e-06（cos=1.0） |
| BM1684X (SE7) | FP16 | 已验证 | **已实测通过** | 拆分图无需量化表，IO float32，例程复测通过 |
| 其他芯片 | - | 未验证 | - | 脚本保留 target 参数，不在支持范围内 |

验证范围：SE9-8 / CV186AH 与 SE9-16 / BM1688（SDK 2.2.0）、SE7 / BM1684X（SDK 26.03.01，glibc 2.31，C++ 例程需以主机 aarch64 g++-9.4 交叉编译），TPU-MLIR 1.30.2。拆分图两种精度的 BModel 已完成 `bmrt_test` 与全量 GIFT-Eval 实机推理（设备 FP32 对官方 PyTorch 参考 MASE 相对偏差 ≤2.3e-4、全部指标 ≤3.2e-4，见 `docs/gift_eval_full.md`）；端侧 Python/C++ 例程已更新到拆分接口（1.1.0）并在 CV186X 完成设备复测（TC-014，2026-11-13）：两精度 64 窗双端输出逐元素一致（`max_abs = 0`），FP32/FP16 对 eager 64/64 单调；BM1688 复测（TC-015，2026-11-16）同样两精度双端 `max_abs = 0`、64/64 单调；BM1684X 复测（TC-016，2026-11-17）两精度双端 `max_abs = 0`、64/64 单调。对照记录见 [docs/test_report.md](./docs/test_report.md) §3.6（CV186X）、§3.7（BM1688）与 §3.8（BM1684X）。

## 8. FAQ

**Q1：为什么 BModel 的输入是 scaled/residual 而不是原始观测？**
LOWESS 的 Tukey 硬选择器在重 mask 窗口上会被 ~1e-6 的归约顺序差放大为业务级偏差（BUG-015），因此分解、归一化、合并与反归一化全部留在主机用官方 PyTorch 执行（逐位一致），设备图只跑数值条件良好的两个 forecaster（对 eager ~4e-7，scaled 空间）。详见 `docs/test_report.md`、`docs/gift_eval_full.md` §2。

**Q2：为什么 BModel 只有 quantile 输出，没有 point 输出？**
point 严格等于该路 quantile 的第 4 行（median，实测逐元素相等），主机切片即可。曾测试的四输出版本在设备上因 TPU-MLIR io_tag 地址重叠导致两输出互相破坏（BUG-016），已废弃。

**Q3：输入可以带缺失值吗？**
原始观测的缺失值需要调用方在主机预处理之前自行插补（官方 GIFT-Eval 全量评测用 LastValueImputation 前向填充），本 sample 的主机预处理 `HostPrePost` 只按 observed mask 做加权归一化、不插补，`tools/prepare_gift_data.py` 会跳过窗口内含 NaN 的序列；**设备图不接受缺失值**——`*_scaled.npy`/`*_residual.npy` 内含 NaN/Inf 会直接报错。

**Q4：支持多变量或动态长度吗？**
不支持。官方默认配置是单变量 512/90 → 30，BModel 为静态图；改变长度或通道数需要重新导出和编译。GIFT-Eval 多变量配置在官方全量评测中按通道逐行展开（`docs/gift_eval_full.md` §1/§2）。

**Q5：为什么导出时关闭了图优化？**
导出器的优化会把 fp32 上的 `+1e-8` 当恒等加删除，而 LOWESS 分母、MAD 尺度、分位数宽度都依赖这些 eps，删除后会出现 NaN。详见 [docs/design.md](./docs/design.md)。

**Q6：为什么 solar/H 的误差比 electricity/H 大？**
solar 的测试尾部窗口从夜间 0 值段开始，未来 30 小时跨越昼夜切换，30 步定长零样本预测本身很难；这不是数值链路问题。参考值见第 5 节。

其他通用问题（环境、编译、量化等）请参考[FAQ](../../docs/FAQ.md)。

## 9. 参考

- 模型：<https://huggingface.co/ibm-granite/granite-timeseries-ttm-r3>（Apache-2.0）
- 官方实现：<https://github.com/ibm-granite/granite-tsfm>
- 评测数据：<https://huggingface.co/datasets/Salesforce/GiftEval>
