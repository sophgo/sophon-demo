[简体中文](./README.md) | [English](./README_EN.md)

# C++ Sample

## Contents

- [1. Environment](#1-environment)
  - [1.1 x86/arm/riscv PCIe](#11-x86armriscv-pcie)
  - [1.2 SoC](#12-soc)
- [2. Compilation](#2-compilation)
  - [2.1 x86/arm/riscv PCIe](#21-x86armriscv-pcie)
  - [2.2 SoC](#22-soc)
- [3. Inference](#3-inference)
  - [3.1 Arguments](#31-arguments)
  - [3.2 Run the forecast](#32-run-the-forecast)
  - [3.3 Outputs](#33-outputs)

The `ttm_bmrt` sample uses the BMRT numeric-tensor API:

| # | Sample | Description |
|---|---|---|
| 1 | ttm_bmrt | BMRT inference through `bm_wrapper.hpp`; no vision dependencies |

```text
ttm_bmrt/
├── main.cpp          # arguments, input loading, timing, output saving
├── ttm.hpp / ttm.cpp # TTM class: model loading, IO validation, inference, release
├── bm_wrapper.hpp    # BMRT wrapper
├── npy.hpp           # NPY reader/writer
└── CMakeLists.txt
```

## 1. Environment

### 1.1 x86/arm/riscv PCIe

On x86/arm/riscv hosts with a PCIe accelerator (SC series), install libsophon as described in the [x86 PCIe guide](../../../docs/Environment_Install_Guide_EN.md#3-x86-pcie-platform-development-and-runtime-environment-construction), the [arm PCIe guide](../../../docs/Environment_Install_Guide_EN.md#5-arm-pcie-platform-development-and-runtime-environment-construction) or the [riscv PCIe guide](../../../docs/Environment_Install_Guide_EN.md#6-riscv-pcie-platform-development-and-runtime-environment-construction).

### 1.2 SoC

On a flashed SoC device, libsophon runtime libraries are pre-installed under `/opt/sophon/`; an x86 host is usually used for cross compilation. See [cross-compiling environment construction](../../../docs/Environment_Install_Guide_EN.md#41-cross-compiling-environment-construction).

> **Note**: the cross-compilation toolchain must match the device firmware's glibc; requirements differ by platform:
>
> - **SE9-8 (CV186X) / SE9-16 (BM1688)**: use aarch64 g++ **11.x** or newer (the SDK 2.2.0 soc-sdk no longer ships libc symbols needed by older toolchains); g++-9 fails with `cannot find .../libc_nonshared.a`. In addition, `lib/libstdc++.so` in the SE9 SDK is a 0-byte placeholder, so the real soname must be linked (`-l:libstdc++.so.6`, already handled in this sample). BM1688 has been re-verified on device in both precisions (2026-11-16, see the sample root README §4.2 and `docs/test_report.md` §3.7).
> - **SE7 (BM1684X)**: the 26.03.01 firmware (libsophon 0.5.3) ships glibc **2.31**; binaries from a container g++ 11.4 demand `GLIBC_2.33/2.34` and fail to start. Compile instead with a host-side aarch64 **g++ 9.4** (glibc 2.31 sysroot, Ubuntu 20.04 cross toolchain); the resulting binary only needs `GLIBC_2.17`. Re-verified on device in both precisions (2026-11-17, TC-016, see `docs/test_report.md` §3.8).

## 2. Compilation

### 2.1 x86/arm/riscv PCIe

```bash
cd cpp/ttm_bmrt
mkdir build && cd build
cmake ..
make
```

The executable `ttm` is written to `cpp/ttm_bmrt`.

### 2.2 SoC

```bash
cd cpp/ttm_bmrt
mkdir build && cd build
# adjust -DSDK to the absolute path of your soc-sdk
# SE9-8 / SE9-16: SDK 2.2.0 se9-soc-sdk; SE7 (BM1684X): SDK 26.03.01 soc-sdk
cmake -DTARGET_ARCH=soc -DSDK=/path_to_sdk/soc-sdk ..
make
```

The executable `ttm.soc` is written to `cpp/ttm_bmrt`.

## 3. Inference

### 3.1 Arguments

```bash
Usage: ttm.soc [options]
  --bmodel=<path>      bmodel file (default: ../../models/CV186X/ttm_r3_cv186x_fp32_1b.bmodel)
  --input=<path>       a <tag>_scaled.npy window (with its <tag>_residual.npy pair) or a directory of split windows (default: ../../datasets/test)
  --dev_id=<id>        TPU device id (default: 0)
  --output_dir=<path>  output directory (default: ./results)
```

C++ arguments use the `--key=value` form (space-separated values are accepted too). The input windows are the host-preprocessed split inputs (produced by `tools/gen_test_inputs.py --split`): each window is a pair `<tag>_scaled.npy` (512 scaled context points) and `<tag>_residual.npy` (90 LOWESS residual points). Any NaN/Inf is rejected.

### 3.2 Run the forecast

Copy `ttm.soc`, the BModel and the split test data to the device, then run:

```bash
./ttm.soc --bmodel=models/CV186X/ttm_r3_cv186x_fp32_1b.bmodel \
    --input=datasets/test --dev_id=0 --output_dir=results
```

FP16 only needs a different `--bmodel`. A single window works too:

```bash
./ttm.soc --bmodel=models/CV186X/ttm_r3_cv186x_fp32_1b.bmodel \
    --input=datasets/test/electricity_H_000_scaled.npy
```

The program prints the output shape per window and the same summary as the Python sample:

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

> 5 warm-up iterations are excluded; the split-graph sample has been re-verified on the SE9-8 (2026-11-13), the SE9-16 (BM1688, 2026-11-16) and the SE7 (BM1684X, 2026-11-17) in both precisions (64 windows each): element-wise identical to the Python sample (`max_abs = 0`); measured numbers in `docs/test_report.md` §3.6/§3.7/§3.8.

### 3.3 Outputs

Each window writes two files under `--output_dir` (the raw forecaster outputs in scaled space):

| File | Shape | Meaning |
|---|---|---|
| `<name>_trend_quantile.npy` | `[9,30,1]` | 9 trend-forecaster quantiles, axis 0 ordered 0.1…0.9 |
| `<name>_resid_quantile.npy` | `[9,30,1]` | 9 residual-forecaster quantiles, axis 0 ordered 0.1…0.9 |

The final point/quantile forecasts in the original scale are produced on the host by `tools/ttm_host_prepost.py` (`postprocess`: median sum + quantile merge + inverse scaling). Names and shapes match the Python sample, so numpy can compare them element-wise.
