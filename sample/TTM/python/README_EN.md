[简体中文](./README.md) | [English](./README_EN.md)

# Python Sample

## Contents

- [1. Environment](#1-environment)
  - [1.1 x86/arm/riscv PCIe](#11-x86armriscv-pcie)
  - [1.2 SoC](#12-soc)
- [2. Inference](#2-inference)
  - [2.1 Arguments](#21-arguments)
  - [2.2 Run the forecast](#22-run-the-forecast)
  - [2.3 Outputs](#23-outputs)

`ttm_sail.py` loads a BModel with SAIL. The BModel is the **forecasters-only split graph**: masked scaling and the LOWESS-like decomposition run on the HOST with the official PyTorch code (`tools/gen_test_inputs.py --split` + `tools/ttm_host_prepost.py`), the device graph runs only the trend/residual forecasters, and the quantile merge plus inverse scaling run on the host. The point forecasts are exactly the quantile median row (index 4). Why the split: see [docs/test_report.md](../docs/test_report.md) (BUG-015 — the LOWESS Tukey hard selector amplifies ~1e-6 reduction-order differences on heavily masked windows).

## 1. Environment

### 1.1 x86/arm/riscv PCIe

On x86/arm/riscv hosts with a PCIe accelerator (SC series), install libsophon and sophon-sail as described in the [x86 PCIe guide](../../../docs/Environment_Install_Guide_EN.md#3-x86-pcie-platform-development-and-runtime-environment-construction), the [arm PCIe guide](../../../docs/Environment_Install_Guide_EN.md#5-arm-pcie-platform-development-and-runtime-environment-construction) or the [riscv PCIe guide](../../../docs/Environment_Install_Guide_EN.md#6-riscv-pcie-platform-development-and-runtime-environment-construction).

numpy is also required:

```bash
pip3 install numpy
```

### 1.2 SoC

On a flashed SoC device, libsophon runtime libraries are pre-installed under `/opt/sophon/`; Python inference additionally needs a sophon-sail build matching the firmware/SDK. See [SoC environment setup](../../../docs/Environment_Install_Guide_EN.md#4-soc-platform-development-and-runtime-environment-construction).

## 2. Inference

No compilation is needed; PCIe and SoC use the same arguments.

### 2.1 Arguments

```bash
usage: ttm_sail.py [--input INPUT] [--bmodel BMODEL] [--dev_id DEV_ID]
                   [--output_dir OUTPUT_DIR]

--input:      one <tag>_scaled.npy window or a directory of split windows (default ../datasets/test)
--bmodel:     BModel path (default ../models/CV186X/ttm_r3_cv186x_fp32_1b.bmodel)
--dev_id:     TPU device id (default 0)
--output_dir: output directory (default ./results)
```

The input windows are the **host-preprocessed split inputs** (not raw observations): each window is a pair `<tag>_scaled.npy` ([512] scaled context) and `<tag>_residual.npy` ([90] LOWESS residual), produced by `tools/gen_test_inputs.py --split --model_dir <hf snapshot> --source_dir <granite-tsfm source>`. Any NaN/Inf in the files is rejected.

### 2.2 Run the forecast

The input windows can be downloaded directly from dfss to `datasets/test` with `./scripts/download.sh --dataset` in the sample root (see root README §3.2). To produce the split inputs from the official GIFT-Eval data on the host instead (PyTorch environment, see sample root README §3.3):

```bash
python3 tools/gen_test_inputs.py --windows datasets/windows/electricity_H.npz \
    --out_dir datasets/test --split \
    --model_dir models/origin/granite-timeseries-ttm-r3 \
    --source_dir models/origin/granite-tsfm/source
```

Then run the sample:

```bash
python3 python/ttm_sail.py \
    --bmodel models/CV186X/ttm_r3_cv186x_fp32_1b.bmodel \
    --input datasets/test \
    --output_dir results
```

FP16 only needs a different `--bmodel`:

```bash
python3 python/ttm_sail.py --bmodel models/CV186X/ttm_r3_cv186x_fp16_1b.bmodel --input datasets/test
```

A single window also works:

```bash
python3 python/ttm_sail.py --bmodel models/CV186X/ttm_r3_cv186x_fp32_1b.bmodel \
    --input datasets/test/electricity_H_000_scaled.npy
```

Per-stage timings are printed at the end:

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

### 2.3 Outputs

Each input window writes two files under `--output_dir` (the raw forecaster outputs in scaled space):

| File | Shape | Meaning |
|---|---|---|
| `<name>_trend_quantile.npy` | `[9,30,1]` | 9 trend-forecaster quantiles, axis 0 ordered 0.1…0.9 |
| `<name>_resid_quantile.npy` | `[9,30,1]` | 9 residual-forecaster quantiles, axis 0 ordered 0.1…0.9 |

The final point/quantile forecasts in the original scale are merged on the host:

```python
from tools.ttm_host_prepost import HostPrePost
pp = HostPrePost("models/origin/granite-timeseries-ttm-r3",
                 "models/origin/granite-tsfm/source")
point, quantiles = pp.postprocess(trend_q, resid_q, loc, scale)  # point = sum of the two medians; quantiles = merge + inverse scaling
```

The C++ sample writes the same file names and shapes, so the outputs can be compared element-wise with numpy.

> The split-graph samples have been re-verified on the SE9-8 (CV186X), SE9-16 (BM1688) and SE7 (BM1684X) devices in both precisions (64 windows each, 2026-11-13 / 2026-11-16 / 2026-11-17): element-wise identical across runtimes (`max_abs = 0`); measured numbers in [docs/test_report.md](../docs/test_report.md) §3.6/§3.7/§3.8. For BM1688/BM1684X just point `--bmodel` at the artifact under `models/BM1688/` or `models/BM1684X/`.
