[简体中文](./README.md) | [English](./README_EN.md)

# TTM

## Contents

- [1. Introduction](#1-introduction)
- [2. Features](#2-features)
  - [2.1 Directory structure](#21-directory-structure)
  - [2.2 SDK features](#22-sdk-features)
- [3. Data preparation and model compilation](#3-data-preparation-and-model-compilation)
  - [3.1 Environment](#31-environment)
  - [3.2 Download model, source and data](#32-download-model-source-and-data)
  - [3.3 Prepare evaluation windows](#33-prepare-evaluation-windows)
  - [3.4 Export ONNX](#34-export-onnx)
  - [3.5 Compile BModel](#35-compile-bmodel)
- [4. Inference](#4-inference)
  - [4.1 Python](#41-python)
  - [4.2 C++](#42-c)
- [5. Accuracy test](#5-accuracy-test)
- [6. Performance test](#6-performance-test)
- [7. Support matrix](#7-support-matrix)
- [8. FAQ](#8-faq)
- [9. References](#9-references)

## 1. Introduction

**TTM R3** (TinyTimeMixer R3) is IBM Granite's lightweight zero-shot time-series forecaster (about 1.41M parameters). The official default revision `512-30-dec-90-r3` takes 512 past observations and directly predicts the next 30 steps together with 9 quantiles (0.1–0.9), without any training or fine-tuning. The model decomposes the signal into trend and residual branches: a small trend forecaster models the long-term path, a residual forecaster models local fluctuations, and the quantiles are merged variance-wise.

This sample ports the official Apache-2.0 checkpoint [ibm-granite/granite-timeseries-ttm-r3](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r3) and runs it on SOPHON CV186X (SE9-8 / CV186AH), BM1688 (SE9-16) and BM1684X (SE7) with a Python and a C++ sample. The deployment uses a **host/device split**: masked scaling, the LOWESS-like decomposition, the quantile merge and the inverse scaling run on the HOST with the official PyTorch code (`tools/ttm_host_prepost.py`, bit-exact with the official eager path), and the device BModel runs only the trend/residual forecasters. The split exists because the LOWESS Tukey hard selector is extremely sensitive to ~1e-6 reduction-order differences on heavily masked windows (see `docs/test_report.md` BUG-015). The official-protocol GIFT-Eval evaluation over all 97 configurations is documented in [docs/gift_eval_full.md](./docs/gift_eval_full.md).

**Model information**

- Device-graph inputs: `scaled [1,512,1]` and `residual [1,90,1]`, FP32, host-preprocessed tensors in scaled space
- Preprocessing (host, official PyTorch): masked std scaling → robust LOWESS-like decomposition → last-90-point residual
- Device-graph outputs: `trend_quantile [1,9,30,1]` and `resid_quantile [1,9,30,1]` (quantiles 0.1…0.9); the point forecast is exactly quantile row 4 (the median), sliced on the host
- Postprocessing (host): quantile merge (`combine_quantiles_fast`) → inverse scaling
- Parameters: 1,414,514; checkpoint revision `ea17cfd2e3edcaea21eb8dcecd18bf88971482fa`
- Official forward: `TinyTimeMixerForDecomposedPrediction` from `granite-tsfm`, commit `9784d87c6336f43350926bc5672ebc32a8bb8b2b`

> Do not use `ibm-research/ttm-r3`: it is released under the non-commercial CC-BY-NC-SA licence. This sample only uses the Apache-2.0 `ibm-granite/granite-timeseries-ttm-r3`.

## 2. Features

### 2.1 Directory structure

```text
TTM/
├── README.md / README_EN.md          # Chinese / English sample documentation
├── model_info.json                   # model and porting information
├── docs/
│   ├── requirements.md               # requirements and acceptance scope
│   ├── design.md                     # design, export and conversion details
│   ├── test_report.md                # test records
│   ├── gift_eval_full.md             # official-protocol 97-config full evaluation record
│   └── porting_template_filled.md    # porting template filled in for TTM
├── python/
│   ├── ttm_sail.py                   # SAIL sample
│   └── README.md / README_EN.md
├── cpp/
│   ├── ttm_bmrt/
│   │   ├── main.cpp / ttm.cpp / ttm.hpp
│   │   ├── bm_wrapper.hpp / npy.hpp
│   │   └── CMakeLists.txt
│   └── README.md / README_EN.md
├── scripts/
│   ├── download.sh                   # download prebuilt artifacts (dfss) and optional upstream sources
│   ├── gen_fp32bmodel_mlir.sh
│   └── gen_fp16bmodel_mlir.sh
├── tools/
│   ├── export_onnx.py                # official weights -> static ONNX (--split = deployable graph)
│   ├── prepare_tpu_onnx.py           # ONNX -> TPU-MLIR friendly graph
│   ├── ttm_host_prepost.py           # host pre/post-processing (scaler + LOWESS + merge)
│   ├── prepare_gift_data.py          # GIFT-Eval -> evaluation windows
│   ├── gen_test_inputs.py            # window NPZ -> per-window .npy (--split outputs split inputs)
│   ├── eval_baseline.py              # official PyTorch baseline
│   ├── check_wrapper.py              # wrapper vs official eager alignment
│   ├── compare_onnx.py               # ONNX vs PyTorch baseline
│   ├── eval_metrics.py               # MSE/MAE/RMSE/wql and alignment
│   └── requirements_model.txt        # host export environment
├── models/                           # prebuilt / exported / compiled artifacts (not committed)
└── datasets/                         # evaluation windows and baseline (not committed)
```

### 2.2 SDK features

- CV186X (SE9-8 / CV186AH SoC), BM1688 (SE9-16 SoC) and BM1684X (SE7 SoC), SDK 2.2.0 / 26.03.01, compiled with TPU-MLIR 1.30.2 (verified on device for all three chips)
- FP32 / FP16 BModel compilation
- Python (SAIL) and C++ (BMRT) inference with the same input contract and timing convention
- Numeric BMRT path only (`bm_wrapper.hpp`); no `bmnn_utils.h`, no BMCV/OpenCV/FFmpeg
- Static shapes: 1 batch, 2 inputs (512 + 90) → 2 outputs (9×30 quantiles each)

## 3. Data preparation and model compilation

### 3.1 Environment

This sample has a host side (export / preprocessing / postprocessing) and a device side (inference):

- **Host export environment**: Python 3.10 with `tools/requirements_model.txt` installed (torch 2.14.1+cpu, transformers 4.51.1, datasets, onnx 1.23.2, onnxruntime 1.23.2, onnxsim 0.7.3, ...), plus `huggingface_hub` and `git`:

```bash
pip3 install -r tools/requirements_model.txt
pip3 install huggingface_hub
```

- **BModel build environment**: TPU-MLIR 1.30.2 (see [TPU-MLIR environment setup](../../docs/Environment_Install_Guide_EN.md#1-tpu-mlir-environmental-installation)); run `scripts/gen_*bmodel_mlir.sh` inside the TPU-MLIR environment.
- **Device environment**: a flashed SoC device already has libsophon under `/opt/sophon/`; the Python sample additionally needs a matching sophon-sail build (see [python/README_EN.md](./python/README_EN.md)); C++ cross-compilation is described in [cpp/README_EN.md](./cpp/README_EN.md). If libbmlib is not found at runtime:

```bash
export LD_LIBRARY_PATH=/opt/sophon/libsophon-current/lib:$LD_LIBRARY_PATH
```

### 3.2 Download model, source and data

Two paths are available: **use the prebuilt artifacts** (recommended; download and go straight to §4–§6) or **export/compile from the official sources** (needed only to reproduce the ONNX/BModel build).

**Path 1: use the provided models and data (dfss)**

```bash
chmod -R +x scripts/
./scripts/download.sh
```

The script downloads and extracts the following prebuilt artifacts from Sophgo dfss (`open@sophgo.com:sophon-demo/TTM/`; with no arguments it fetches everything and skips directories that already exist):

| Content | Option | Location |
|---|---|---|
| CV186X BModels (FP32/FP16) | `--CV186X` | `models/CV186X/ttm_r3_cv186x_{fp32,fp16}_1b.bmodel` |
| BM1688 BModels (FP32/FP16) | `--BM1688` | `models/BM1688/ttm_r3_bm1688_{fp32,fp16}_1b.bmodel` |
| BM1684X BModels (FP32/FP16) | `--BM1684X` | `models/BM1684X/ttm_r3_bm1684x_{fp32,fp16}_1b.bmodel` |
| Exported ONNX graphs | `--onnx` | `models/onnx/ttm_r3.onnx`, `ttm_r3_tpu.onnx` |
| Evaluation windows and device inputs | `--dataset` | `datasets/test/` (64 split windows + loc/scale), `datasets/windows/` (GIFT-Eval windows) |
| Frozen PyTorch baseline | `--baseline` | `datasets/baseline/predictions_tail.npz` (with `.meta.json`) |

After that you can jump to [§4 Inference](#4-inference): `datasets/test` already contains the §3.3 device inputs and `models/CV186X` etc. already contain the §3.5 BModels.

**Path 2: export and compile from the official sources**

```bash
./scripts/download.sh --source
```

Pinned revisions fetched from the official releases:

| Content | Location | Revision |
|---|---|---|
| Checkpoint | `models/origin/granite-timeseries-ttm-r3` | `ea17cfd2…` |
| Official source | `models/origin/granite-tsfm/source` | `9784d87c…` |
| GIFT-Eval data | `datasets/gift_eval/{electricity,solar}/H` | `30841734…` |

Then run §3.3 (prepare evaluation windows), §3.4 (export ONNX) and §3.5 (compile BModel) in order. Options can be combined, e.g. `./scripts/download.sh --source --dataset --baseline` to re-export only while reusing the dfss data; `--all` downloads everything (prebuilt artifacts + upstream sources).

### 3.3 Prepare evaluation windows

> If `./scripts/download.sh` (with `--dataset`) has already been run, `datasets/test` and `datasets/windows` are ready and this section can be skipped.

Accuracy is measured on the official evaluation dataset used by the R3 zero-shot release, Salesforce **GIFT-Eval**. Each window takes the last 542 points of a series: 512 context and 30 ground-truth steps. The official `test_data` also builds its instances at the tail of each series, but the full leaderboard uses a per-task horizon; this sample always uses the model's default 30-step horizon, so these numbers are a fixed-horizon real-data evaluation, not a reproduction of the full 97-task leaderboard (the 97-config full evaluation is documented in [docs/gift_eval_full.md](./docs/gift_eval_full.md)):

```bash
python3 tools/prepare_gift_data.py --spec electricity:H --spec solar:H \
    --out_dir datasets/windows
```

Each `--spec` writes up to 32 windows (`--test_num`); window indices, offsets and the split are recorded in `metadata.json`.

**Produce the device-sample inputs (split architecture)** — the windows are preprocessed on the host with masked std scaling + LOWESS (official PyTorch, one window at a time), writing two `.npy` files (scaled/residual) per window:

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

> The preprocessing must run one window at a time (as `HostPrePost.preprocess` already does): batched conv1d uses a different reduction order than batch=1, which flips the Tukey hard selector on MAD-collapsed windows (BUG-017).

### 3.4 Export ONNX

> If `./scripts/download.sh` (with `--onnx`) has already been run, `models/onnx/ttm_r3.onnx` and `ttm_r3_tpu.onnx` are ready and this section can be skipped.

```bash
python3 tools/export_onnx.py --split \
    --model_dir models/origin/granite-timeseries-ttm-r3 \
    --output models/onnx/ttm_r3.onnx
python3 tools/prepare_tpu_onnx.py --split \
    --onnx models/onnx/ttm_r3.onnx \
    --output models/onnx/ttm_r3_tpu.onnx
```

- `export_onnx.py --split` replays the official `_forward_decomposed` but exports only the two forecasters (inputs scaled/residual, outputs the two quantile tensors) as a static opset-18 graph verified by `onnx.checker`.
- `prepare_tpu_onnx.py --split` applies semantics-preserving mechanical rewrites (ReduceMean axes to attribute, CastLike→Cast, constant folding; the non-trailing-axis TopK transpose wrap only applies to the full graph that contains TopK — the split graph has none, so it is a no-op there) and writes an opset-17/IR-9 deployment graph. See [docs/design.md](./docs/design.md).
- On the split graph the point output is exactly quantile row 4 (the median) of each forecaster, so no separate point tensor is exported.

### 3.5 Compile BModel

> If `./scripts/download.sh` (with the matching chip option) has already been run, `models/CV186X/`, `models/BM1688/` or `models/BM1684X/` already contains the prebuilt BModels and this section can be skipped.

Inside the TPU-MLIR environment (the `target` argument accepts `cv186x`, `bm1688` or `bm1684x`):

```bash
cd scripts
./gen_fp32bmodel_mlir.sh cv186x
./gen_fp16bmodel_mlir.sh cv186x
./gen_fp32bmodel_mlir.sh bm1688     # SE9-16 (BM1688)
./gen_fp16bmodel_mlir.sh bm1688
./gen_fp32bmodel_mlir.sh bm1684x    # SE7 (BM1684X)
./gen_fp16bmodel_mlir.sh bm1684x
```

Artifacts are written to `models/CV186X/`, `models/BM1688/` or `models/BM1684X/` as `ttm_r3_<chip>_<prec>_1b.bmodel` (e.g. `ttm_r3_cv186x_fp32_1b.bmodel`).

Both precisions need no quantisation table (the LOWESS/scaler have left the graph; the split graph needs no calibration / qtable).

## 4. Inference

### 4.1 Python

See [python/README_EN.md](./python/README_EN.md) for the environment.

```bash
python3 python/ttm_sail.py \
    --bmodel models/CV186X/ttm_r3_cv186x_fp32_1b.bmodel \
    --input datasets/test \
    --output_dir results
```

Each window produces `<name>_trend_quantile.npy [9,30,1]` and `<name>_resid_quantile.npy [9,30,1]`, and the program prints per-stage timings and windows/s.

### 4.2 C++

See [cpp/README_EN.md](./cpp/README_EN.md) for compilation and deployment.

```bash
cd cpp/ttm_bmrt
cmake -S . -B build -DTARGET_ARCH=soc -DSDK=<se9-soc-sdk>
cmake --build build -j
./ttm.soc --bmodel=../../models/CV186X/ttm_r3_cv186x_fp32_1b.bmodel \
    --input=../../datasets/test --output_dir=./results
```

The C++ sample uses the same inputs, warm-up count, timing stages and summary layout as Python, so the NPY files under `results/` can be compared directly.

> Note: both samples consume the host-preprocessed split windows from §3.3 (`--split` outputs), not raw observations; the point and final quantile forecasts are merged on the host by `tools/ttm_host_prepost.py`. The split-graph samples (`ttm_sail.py` 1.1.0 / `ttm.soc`) have been re-verified on the SE9-8 device (2026-11-13), the SE9-16 device (2026-11-16) and the SE7 device (2026-11-17, 64 windows × both precisions each): the two runtimes are element-wise identical (`max_abs = 0`) on all of them; measured numbers are in §5/§6 and [docs/test_report.md](./docs/test_report.md) §3.6–§3.8.

## 5. Accuracy test

The device BModel emits the two quantile tensors in scaled space; task metrics in the original scale are computed on the host after the `tools/ttm_host_prepost.py` merge. The measured **split-graph** results on GIFT-Eval are in [docs/gift_eval_full.md](./docs/gift_eval_full.md): device FP32 matches the official PyTorch reference with MASE relative deviation ≤2.3e-4 (≤3.2e-4 across all 12 metrics); FP16 agrees with FP32 within 1% on 90/97 configs — of the remaining 7, six are recursive configs at 1.0–2.7% and the largest is the 30-step recursive `bizitobs_application/10S/long` (+15.0%).

```bash
# Split-graph outputs: merge on the host with the loc/scale written by
# gen_test_inputs.py --split, then score (loc/scale live in the
# gen_test_inputs --out_dir, e.g. datasets/test/<tag>_loc.npy; if --loc/--scale
# are omitted the tool looks next to --windows and tells you when missing)
python3 tools/eval_metrics.py \
    --windows datasets/windows/electricity_H.npz \
    --pred results \
    --loc datasets/test/electricity_H_loc.npy \
    --scale datasets/test/electricity_H_scale.npy

# Compare against a frozen baseline (optional --reference; when the NPZ has a
# .meta.json sidecar, rows are selected by dataset tag automatically)
python3 tools/eval_metrics.py \
    --windows datasets/windows/electricity_H.npz \
    --pred results \
    --loc datasets/test/electricity_H_loc.npy \
    --scale datasets/test/electricity_H_scale.npy \
    --reference datasets/baseline/predictions_tail.npz
```

Metrics: MSE/MAE/RMSE for the point forecast, weighted quantile loss `mean_q(2·Σpinball_q/Σ|target|)` (each quantile level scored as a weighted sum loss, then averaged — matching gluonts' `MeanWeightedSumQuantileLoss`), and with `--reference` the max abs error / cosine similarity; NaN/Inf fails immediately. Monotonicity: non-monotonic windows are counted and reported by default; pass `--strict-monotonic` to fail on them.

Host split-graph ONNX (FP32, ORT) reference on the 64 official test windows (host preprocess + merge + inverse scaling):

| Dataset | Windows | MSE | MAE | RMSE | wql |
|---|---|---|---|---|---|
| electricity/H | 32 | 6491.20 | 47.28 | 59.86 | 0.11757 |
| solar/H | 32 | 1086.03 | 15.43 | 28.88 | 2.18054 |

SE9-8 device task metrics (64 windows, device quantile outputs merged on the host; C++ and Python outputs are element-wise identical):

| Precision | Dataset | MSE | MAE | RMSE | wql |
|---|---|---|---|---|---|
| FP32 | electricity/H | 6491.20 | 47.28 | 59.86 | 0.11757 |
| FP32 | solar/H | 1086.03 | 15.43 | 28.88 | 2.18054 |
| FP16 | electricity/H | 6490.24 | 47.27 | 59.85 | 0.11755 |
| FP16 | solar/H | 1086.01 | 15.42 | 28.88 | 2.18018 |

Notes:

- Python and C++ outputs are element-wise identical (`max_abs = 0`) for FP32 and FP16 on the same BModel.

Split-graph sample (current delivery architecture), SE9-8 device re-verification (64 windows, 2026-11-13; device quantile outputs merged on the host and compared against the official eager path):

| Precision | point max_abs | quantile max_abs | point cos_min | Finiteness | Merged-quantile monotonicity |
|---|---:|---:|---:|---|---|
| FP32 | 4.2725e-04 | 4.8828e-04 | 0.99999981 | 64/64 | 64/64 monotonic |
| FP16 | 6.6064e-01 | 1.0824e+00 | 0.99999957 | 64/64 | 64/64 monotonic |

- Cross-end consistency: the `trend_quantile`/`resid_quantile` NPY files from Python and C++ are element-wise identical (`max_abs = 0`) for both precisions; see `docs/test_report.md` §3.6.

Split-graph sample, SE9-16 (BM1688) device re-verification (64 windows, 2026-11-16; same official-eager comparison):

| Precision | point max_abs | quantile max_abs | point cos_min | Finiteness | Merged-quantile monotonicity |
|---|---:|---:|---:|---|---|
| FP32 | 4.2725e-04 | 4.8828e-04 | 0.99999981 | 64/64 | 64/64 monotonic |
| FP16 | 6.6064e-01 | 1.0824e+00 | 0.99999927 | 64/64 | 64/64 monotonic |

- Cross-end consistency: `max_abs = 0` for both precisions (128 files each); see `docs/test_report.md` §3.7.

BM1688 vs CV186X (C++ outputs compared element-wise, 128 files per precision):

| Precision | max_abs | cos_min |
|---|---:|---:|
| FP32 | **0.0 (bit-identical)** | — |
| FP16 | 0.00888991 | 0.99999006 |

FP32 outputs are bit-identical across the two chips, indicating consistent FP32 numeric behavior; FP16 differs within expectation (independent per-chip compilation).

Split-graph sample, SE7 (BM1684X) device re-verification (64 windows, 2026-11-17; same official-eager comparison):

| Precision | point max_abs | quantile max_abs | point cos_min | Finiteness | Merged-quantile monotonicity |
|---|---:|---:|---:|---|---|
| FP32 | 4.2720e-04 | 4.8828e-04 | 0.99999984 | 64/64 | 64/64 monotonic |
| FP16 | 7.0470e-01 | 1.1130e+00 | 0.99999934 | 64/64 | 64/64 monotonic |

BM1684X vs BM1688 / CV186X (C++ outputs compared element-wise, 128 files per precision): FP32 max_abs 1.5497e-06 (cos = 1.0), FP16 3.9063e-03.

- Cross-end consistency: `max_abs = 0` for both precisions (128 files each); see `docs/test_report.md` §3.6–§3.8.

## 6. Performance test

### 6.1 bmrt_test

```bash
bmrt_test --bmodel models/CV186X/ttm_r3_cv186x_fp32_1b.bmodel
```

### 6.2 Sample performance

Both samples use the same convention: 5 warm-up runs are excluded, then every window is measured, with identical output formatting:

```text
[ TTM preprocess_time]  loops:   64 avg: x.xxx ms
[ TTM  inference_time]  loops:   64 avg: x.xxx ms
[TTM postprocess_time]  loops:   64 avg: x.xxx ms
[        TTM   total  ]  loops:   64 avg: x.xxx ms
[        TTM    speed  ]  windows/s: xx.xx
```

Fixed 1 batch, inputs 512 (scaled) + 90 (residual) → two 9×30 quantile outputs; the batch dimension is not amortised.

SE9-8 device numbers (64 test windows, 5 warm-up runs excluded):

**Split-graph samples (current delivery architecture, measured 2026-11-13):**

| Sample | Precision | preprocess | inference | postprocess | total | speed |
|---|---|---:|---:|---:|---:|---:|
| C++ | FP32 | 0.084 ms | 2.898 ms | 0.168 ms | 3.158 ms | 316.645 windows/s |
| C++ | FP16 | 0.084 ms | 1.286 ms | 0.169 ms | 1.548 ms | 646.144 windows/s |
| Python | FP32 | 2.352 ms | 3.299 ms | 0.833 ms | 6.544 ms | 152.80 windows/s |
| Python | FP16 | 2.156 ms | 1.640 ms | 0.766 ms | 4.620 ms | 216.44 windows/s |

**Split-graph samples, SE9-16 (BM1688) device, measured 2026-11-16:**

| Sample | Precision | preprocess | inference | postprocess | total | speed |
|---|---|---:|---:|---:|---:|---:|
| C++ | FP32 | 0.099 ms | 2.873 ms | 0.177 ms | 3.157 ms | 316.725 windows/s |
| C++ | FP16 | 0.085 ms | 1.277 ms | 0.168 ms | 1.538 ms | 650.270 windows/s |
| Python | FP32 | 2.132 ms | 3.215 ms | 0.760 ms | 6.164 ms | 162.24 windows/s |
| Python | FP16 | 2.143 ms | 1.657 ms | 0.783 ms | 4.641 ms | 215.48 windows/s |

**Split-graph samples, SE7 (BM1684X) device, measured 2026-11-17:**

| Sample | Precision | preprocess | inference | postprocess | total | speed |
|---|---|---:|---:|---:|---:|---:|
| C++ | FP32 | 0.072 ms | 1.784 ms | 0.110 ms | 1.972 ms | 507.062 windows/s |
| C++ | FP16 | 0.070 ms | 1.172 ms | 0.103 ms | 1.351 ms | 740.360 windows/s |
| Python | FP32 | 1.726 ms | 2.040 ms | 0.543 ms | 4.356 ms | 229.56 windows/s |
| Python | FP16 | 1.679 ms | 1.432 ms | 0.528 ms | 3.683 ms | 271.51 windows/s |

`bmrt_test` (single loop, zero input, measured on the split-graph artifacts 2026-12-17), CV186X (SE9-8):

| Precision | launch total | npu | cpu |
|---|---:|---:|---:|
| FP32 | 2890 us | 2775 us | 115 us |
| FP16 | 1251 us | 1145 us | 106 us |

`bmrt_test` (single loop, zero input), BM1688 (SE9-16):

| Precision | launch total | npu | cpu |
|---|---:|---:|---:|
| FP32 | 2896 us | 2753 us | 143 us |
| FP16 | 1310 us | 1164 us | 146 us |

`bmrt_test` (single loop, zero input), BM1684X (SE7):

| Precision | launch total | npu | cpu |
|---|---:|---:|---:|
| FP32 | 1943 us | 1797 us | 146 us |
| FP16 | 1324 us | 1198 us | 126 us |

## 7. Support matrix

| Platform | Precision | BModel | Device inference | Notes |
|---|---|---|---|---|
| CV186X (SE9-8) | FP32 | built | **verified** | split graph, float32 IO, sample retest passed |
| CV186X (SE9-8) | FP16 | built | **verified** | split graph needs no quantisation table, IO float32, sample retest passed |
| BM1688 (SE9-16) | FP32 | built | **verified** | outputs bit-identical to CV186X FP32; sample retest passed (TC-015) |
| BM1688 (SE9-16) | FP16 | built | **verified** | 64/64 monotonic; sample retest passed (TC-015) |
| BM1684X (SE7) | FP32 | built | **verified** | split graph, float32 IO; FP32 outputs differ from CV186X/BM1688 by max_abs 1.5e-06 (cos = 1.0) |
| BM1684X (SE7) | FP16 | built | **verified** | split graph needs no quantisation table, IO float32, sample retest passed |
| Other chips | - | not verified | - | `target` argument exists but unverified beyond the chips above |

Verification scope: SE9-8 / CV186AH and SE9-16 / BM1688 (SDK 2.2.0) and SE7 / BM1684X (SDK 26.03.01, glibc 2.31 — cross-compile the C++ sample with the host aarch64 g++-9.4), TPU-MLIR 1.30.2. Both split-graph precisions passed `bmrt_test` and the full GIFT-Eval device inference (device FP32 matches the official PyTorch reference with MASE relative deviation ≤2.3e-4 and ≤3.2e-4 across all metrics, see `docs/gift_eval_full.md`). The host-side Python/C++ samples were updated to the split interface (1.1.0) and re-verified on device (TC-014 SE9-8 2026-11-13; TC-015 SE9-16 2026-11-16; TC-016 SE7 2026-11-17): Python and C++ outputs are element-wise identical (`max_abs = 0`) across both precisions on all three chips; FP32/FP16 give 64/64 monotonic merged quantiles against eager everywhere. Details in [docs/test_report.md](./docs/test_report.md) §3.6–§3.8.

## 8. FAQ

**Q1: Why are the BModel inputs `scaled`/`residual` instead of raw observations?**
The LOWESS Tukey hard selector is extremely sensitive to ~1e-6 reduction-order differences on heavily masked windows and can amplify them into business-level errors (BUG-015). Decomposition, scaling, quantile merging and inverse scaling therefore all run on the host with the official PyTorch code (bit-exact), and the device graph only executes the two numerically well-conditioned forecasters (~4e-7 vs eager, in scaled space). See `docs/test_report.md` and `docs/gift_eval_full.md` §2.

**Q2: Why does the BModel only have quantile outputs, no point output?**
The point forecast is exactly the median row of each quantile tensor (`quantile[:,4]`, verified element-wise), so the host just slices it. An earlier four-output version corrupted its own outputs on device because of a TPU-MLIR io_tag buffer overlap (BUG-016) and was abandoned.

**Q3: Can the input contain missing values?**
Missing values in the raw observations must be imputed by the caller before host preprocessing (the official full GIFT-Eval evaluation uses LastValueImputation forward fill); this sample's host preprocessing `HostPrePost` only performs mask-weighted normalization and does not impute, and `tools/prepare_gift_data.py` skips series whose window contains NaN. The **device graph does not accept missing values** — NaN/Inf inside `*_scaled.npy`/`*_residual.npy` raises an error immediately.

**Q4: Multivariate or dynamic lengths?**
Not supported. The official default is univariate 512 → 30 and the BModel is static; changing lengths or channel counts requires a new export and compilation. Multivariate GIFT-Eval configs are expanded channel-by-channel in the official full evaluation (`docs/gift_eval_full.md` §1/§2).

**Q5: Why is graph optimisation disabled during export?**
The exporter's optimisation drops `+1e-8` on fp32 tensors as an identity add, but the LOWESS denominator, MAD scale and quantile widths rely on those epsilons; removing them produces NaN. See [docs/design.md](./docs/design.md).

**Q6: Why is solar/H worse than electricity/H?**
The solar test windows start in a night-time all-zero segment, and the next 30 hours cross a day/night boundary; a fixed 30-step zero-shot forecast is inherently hard there. It is not a numerical issue in the deployment chain.

For general questions (environment, compilation, quantization, etc.), see the [FAQ](../../docs/FAQ_EN.md).

## 9. References

- Model: <https://huggingface.co/ibm-granite/granite-timeseries-ttm-r3> (Apache-2.0)
- Official implementation: <https://github.com/ibm-granite/granite-tsfm>
- Dataset: <https://huggingface.co/datasets/Salesforce/GiftEval>
