[简体中文](./README.md) | [English](./README_EN.md)

# Python例程

## 目录

- [1. 环境准备](#1-环境准备)
  - [1.1 x86/arm/riscv PCIe平台](#11-x86armriscv-pcie平台)
  - [1.2 SoC平台](#12-soc平台)
- [2. 推理测试](#2-推理测试)
  - [2.1 参数说明](#21-参数说明)
  - [2.2 测试时序预测](#22-测试时序预测)
  - [2.3 输出说明](#23-输出说明)

python目录下提供 `ttm_sail.py`，使用 SAIL 加载 BModel。BModel 是 **forecasters-only 拆分图**：归一化与 LOWESS-like 分解在主机用官方 PyTorch 完成（`tools/gen_test_inputs.py --split` + `tools/ttm_host_prepost.py`），设备图只跑趋势/残差两个预测器；点预测严格等于分位数第 4 行（median），分位数合并与反归一化在主机完成。这样拆分的原因见 [docs/test_report.md](../docs/test_report.md)（BUG-015：LOWESS Tukey 硬选择器在重 mask 窗口上被 ~1e-6 归约差放大）。

## 1. 环境准备

### 1.1 x86/arm/riscv PCIe平台

如果您在 x86/arm/riscv 平台安装了 PCIe 加速卡（如 SC 系列），需要安装 libsophon 和 sophon-sail，具体请参考 [x86-pcie 平台的开发和运行环境搭建](../../../docs/Environment_Install_Guide.md#3-x86-pcie平台的开发和运行环境搭建)、[arm-pcie 平台的开发和运行环境搭建](../../../docs/Environment_Install_Guide.md#5-arm-pcie平台的开发和运行环境搭建) 或 [riscv-pcie 平台的开发和运行环境搭建](../../../docs/Environment_Install_Guide.md#6-riscv-pcie平台的开发和运行环境搭建)。

此外需要 numpy：

```bash
pip3 install numpy
```

### 1.2 SoC平台

SoC 设备刷机后，`/opt/sophon/` 下已预装 libsophon 等运行库；Python 推理还需要设备端安装 sophon-sail（与固件/SDK 版本匹配）。具体请参考 [SoC 平台运行环境搭建](../../../docs/Environment_Install_Guide.md#4-soc平台的运行环境搭建)。

## 2. 推理测试

Python 例程不需要编译，PCIe 和 SoC 平台的参数与运行方式相同。

### 2.1 参数说明

```bash
usage: ttm_sail.py [--input INPUT] [--bmodel BMODEL] [--dev_id DEV_ID]
                   [--output_dir OUTPUT_DIR]

--input:      单个 <tag>_scaled.npy 窗口，或存放拆分窗口对的目录（默认 ../datasets/test）
--bmodel:     BModel 路径（默认 ../models/CV186X/ttm_r3_cv186x_fp32_1b.bmodel）
--dev_id:     TPU 设备 id（默认 0）
--output_dir: 结果输出目录（默认 ./results）
```

输入窗口是**主机预处理后的拆分输入**（不是原始观测）：每个窗口由 `<tag>_scaled.npy`（[512] 缩放后上下文）和 `<tag>_residual.npy`（[90] LOWESS 残差）两个文件组成，由 `tools/gen_test_inputs.py --split --model_dir <hf快照> --source_dir <granite-tsfm源码>` 生成。文件内容含 NaN/Inf 会直接报错。

### 2.2 测试时序预测

输入窗口可直接通过例程根目录的 `./scripts/download.sh --dataset` 从 dfss 下载到 `datasets/test`（见根 README §3.2）。如需从官方 GIFT-Eval 数据自行生成拆分输入（需要 PyTorch 环境，见例程根 README §3.3）：

```bash
python3 tools/gen_test_inputs.py --windows datasets/windows/electricity_H.npz \
    --out_dir datasets/test --split \
    --model_dir models/origin/granite-timeseries-ttm-r3 \
    --source_dir models/origin/granite-tsfm/source
```

然后运行例程：

```bash
python3 python/ttm_sail.py \
    --bmodel models/CV186X/ttm_r3_cv186x_fp32_1b.bmodel \
    --input datasets/test \
    --output_dir results
```

FP16 只需替换 `--bmodel`：

```bash
python3 python/ttm_sail.py --bmodel models/CV186X/ttm_r3_cv186x_fp16_1b.bmodel --input datasets/test
```

也可以只测一个窗口：

```bash
python3 python/ttm_sail.py --bmodel models/CV186X/ttm_r3_cv186x_fp32_1b.bmodel \
    --input datasets/test/electricity_H_000_scaled.npy
```

测试结束后打印分段耗时：

```text
############################
SUMMARY: TTM R3 forecast (split graph)
############################
[ TTM preprocess_time]  loops:   64 avg:   x.xxx ms
[ TTM  inference_time]  loops:   64 avg:   x.xxx ms
[TTM postprocess_time]  loops:   64 avg:   x.xxx ms
[        TTM   total  ]  loops:   64 avg:   x.xxx ms
[        TTM    speed  ]  windows/s: xx.xx
```

### 2.3 输出说明

`--output_dir` 下每个输入窗口生成两个文件（scaled 空间的原始预测器输出）：

| 文件 | 形状 | 含义 |
|---|---|---|
| `<name>_trend_quantile.npy` | `[9,30,1]` | 趋势预测器 9 个分位数，轴 0 顺序 0.1…0.9 |
| `<name>_resid_quantile.npy` | `[9,30,1]` | 残差预测器 9 个分位数，轴 0 顺序 0.1…0.9 |

最终点预测/分位数（原始量纲）由主机合并得到：

```python
from tools.ttm_host_prepost import HostPrePost
pp = HostPrePost("models/origin/granite-timeseries-ttm-r3",
                 "models/origin/granite-tsfm/source")
point, quantiles = pp.postprocess(trend_q, resid_q, loc, scale)  # point = 两路 median 之和；quantiles = 合并 + 反归一化
```

C++ 例程输出文件名与形状完全一致，可直接用 `numpy` 逐元素比较。

> 拆分图例程已在 SE9-8 (CV186X)、SE9-16 (BM1688) 与 SE7 (BM1684X) 设备完成两精度复测（64 窗，2026-11-13 / 2026-11-16 / 2026-11-17）：各端输出逐元素一致（`max_abs = 0`），实测数据见 [docs/test_report.md](../docs/test_report.md) §3.6/§3.7/§3.8。BM1688/BM1684X 只需替换 `--bmodel` 为 `models/BM1688/` 或 `models/BM1684X/` 下对应产物。
