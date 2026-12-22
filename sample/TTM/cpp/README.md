[简体中文](./README.md) | [English](./README_EN.md)

# C++例程

## 目录

- [1. 环境准备](#1-环境准备)
  - [1.1 x86/arm/riscv PCIe平台](#11-x86armriscv-pcie平台)
  - [1.2 SoC平台](#12-soc平台)
- [2. 程序编译](#2-程序编译)
  - [2.1 x86/arm/riscv PCIe平台](#21-x86armriscv-pcie平台)
  - [2.2 SoC平台](#22-soc平台)
- [3. 推理测试](#3-推理测试)
  - [3.1 参数说明](#31-参数说明)
  - [3.2 测试时序预测](#32-测试时序预测)
  - [3.3 输出说明](#33-输出说明)

cpp 目录提供 BMRT 数值张量例程：

| 序号 | C++例程 | 说明 |
|---|---|---|
| 1 | ttm_bmrt | 使用 BMRT 推理，`bm_wrapper.hpp` 数值路径，无视觉依赖 |

目录内容：

```text
ttm_bmrt/
├── main.cpp          # 参数解析、输入读取、计时、结果保存
├── ttm.hpp / ttm.cpp # TTM 类：BModel 加载、IO 校验、推理与资源释放
├── bm_wrapper.hpp    # BMRT 接口封装
├── npy.hpp           # NPY 读写
└── CMakeLists.txt
```

## 1. 环境准备

### 1.1 x86/arm/riscv PCIe平台

如果您在 x86/arm/riscv 平台安装了 PCIe 加速卡（如 SC 系列），需要安装 libsophon，具体步骤可参考 [x86-pcie 平台的开发和运行环境搭建](../../../docs/Environment_Install_Guide.md#3-x86-pcie平台的开发和运行环境搭建)、[arm-pcie 平台的开发和运行环境搭建](../../../docs/Environment_Install_Guide.md#5-arm-pcie平台的开发和运行环境搭建) 或 [riscv-pcie 平台的开发和运行环境搭建](../../../docs/Environment_Install_Guide.md#6-riscv-pcie平台的开发和运行环境搭建)。

### 1.2 SoC平台

SoC 设备刷机后，`/opt/sophon/` 下已预装 libsophon 运行库；通常还需要一台 x86 主机用于交叉编译。交叉编译环境搭建请参考 [交叉编译环境搭建](../../../docs/Environment_Install_Guide.md#41-交叉编译环境搭建)。

> **注意**：交叉编译工具链需匹配设备固件的 glibc 版本，两类平台要求不同：
>
> - **SE9-8（CV186X）/ SE9-16（BM1688）**：使用 aarch64 g++ **11.x** 及以上版本交叉编译（SDK 2.2.0 的 soc-sdk 不再提供旧版工具链所需的 libc 符号），使用 g++-9 会报 `cannot find .../libc_nonshared.a`。另外 SE9 SDK 的 `lib/libstdc++.so` 是 0 字节占位文件，CMake 中需链接实际 soname `-l:libstdc++.so.6`（本例程已处理）。BM1688 已在设备完成两精度复测（2026-11-16，见例程根 README §4.2 与 `docs/test_report.md` §3.7）。
> - **SE7（BM1684X）**：固件 26.03.01（libsophon 0.5.3）的 glibc 为 **2.31**，容器内 g++ 11.4 产物会要求 `GLIBC_2.33/2.34` 而无法运行；必须改用主机侧 aarch64 **g++ 9.4**（glibc 2.31 sysroot，Ubuntu 20.04 交叉工具链）编译，产物仅需 `GLIBC_2.17`。已在设备完成两精度复测（2026-11-17，TC-016，见 `docs/test_report.md` §3.8）。

## 2. 程序编译

### 2.1 x86/arm/riscv PCIe平台

```bash
cd cpp/ttm_bmrt
mkdir build && cd build
cmake ..
make
```

编译完成后，会在 `cpp/ttm_bmrt` 目录下生成 `ttm`。

### 2.2 SoC平台

```bash
cd cpp/ttm_bmrt
mkdir build && cd build
# 请根据实际情况修改 -DSDK 的路径，需使用绝对路径
# SE9-8 / SE9-16: SDK 2.2.0 的 se9-soc-sdk；SE7 (BM1684X): SDK 26.03.01 的 soc-sdk
cmake -DTARGET_ARCH=soc -DSDK=/path_to_sdk/soc-sdk ..
make
```

编译完成后，会在 `cpp/ttm_bmrt` 目录下生成 `ttm.soc`。

## 3. 推理测试

### 3.1 参数说明

```bash
Usage: ttm.soc [options]
  --bmodel=<path>      bmodel file (default: ../../models/CV186X/ttm_r3_cv186x_fp32_1b.bmodel)
  --input=<path>       a <tag>_scaled.npy window (with its <tag>_residual.npy pair) or a directory of split windows (default: ../../datasets/test)
  --dev_id=<id>        TPU device id (default: 0)
  --output_dir=<path>  output directory (default: ./results)
```

C++ 传参使用等号形式，例如 `--bmodel=xxx`（同时兼容 `--bmodel xxx`）。输入窗口是主机预处理后的拆分输入（`tools/gen_test_inputs.py --split` 生成），每个窗口由 `<tag>_scaled.npy`（512 点缩放后上下文）和 `<tag>_residual.npy`（90 点 LOWESS 残差）组成；内容含 NaN/Inf 会直接报错。

### 3.2 测试时序预测

将 `ttm.soc`、BModel 和拆分测试数据拷贝到设备后执行：

```bash
./ttm.soc --bmodel=models/CV186X/ttm_r3_cv186x_fp32_1b.bmodel \
    --input=datasets/test --dev_id=0 --output_dir=results
```

FP16 只需替换 `--bmodel`。单个窗口也可以直接传入文件：

```bash
./ttm.soc --bmodel=models/CV186X/ttm_r3_cv186x_fp32_1b.bmodel \
    --input=datasets/test/electricity_H_000_scaled.npy
```

执行后会逐窗口打印输出形状，并给出与 Python 例程完全相同的 summary：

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

> 预热 5 次不计入统计；拆分图例程已在 SE9-8（2026-11-13）、SE9-16 (BM1688)（2026-11-16）与 SE7 (BM1684X)（2026-11-17）完成两精度复测（64 窗）：与 Python 例程输出逐元素一致（`max_abs = 0`），实测数据见 `docs/test_report.md` §3.6/§3.7/§3.8。

### 3.3 输出说明

每个输入窗口在 `--output_dir` 下生成（scaled 空间的原始预测器输出）：

| 文件 | 形状 | 含义 |
|---|---|---|
| `<name>_trend_quantile.npy` | `[9,30,1]` | 趋势预测器 9 个分位数，轴 0 顺序 0.1…0.9 |
| `<name>_resid_quantile.npy` | `[9,30,1]` | 残差预测器 9 个分位数，轴 0 顺序 0.1…0.9 |

最终点预测/分位数（原始量纲）由主机用 `tools/ttm_host_prepost.py` 的 `postprocess` 合并 + 反归一化得到（点预测 = 两路 median 之和）。与 Python 例程输出同名、同形状，可直接用 `numpy` 逐元素比较。
