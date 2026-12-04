# WeVisOne-VL-4B

## 目录

- [1. 简介与特性](#1-简介与特性)
- [2. 运行环境准备](#2-运行环境准备)
- [3. 模型准备](#3-模型准备)
  - [3.1 使用提供的模型](#31-使用提供的模型)
  - [3.2 自行编译](#32-自行编译)
- [4. 例程测试](#4-例程测试)
- [5. 精度测试](#5-精度测试)
- [6. 性能测试](#6-性能测试)
  - [6.1 语言主干性能](#61-语言主干性能)
  - [6.2 程序运行性能](#62-程序运行性能)

## 1. 简介与特性

WeVisOne-VL-4B 根据一张 RGB 图像和一段目标描述生成定位框；抠图模式还为每个实例生成与原图同尺寸的 alpha。例程在 CV84X6（BM1684X2）上通过 Python 和 libsophon BMRT 运行，支持以下配置。[腾讯参考实现](https://github.com/Tencent/WeVisOne-VL/tree/80ecbdddb9526727c312f2c837d97e0ddf04e01f) · [原始权重](https://huggingface.co/tencent/WeVisOne-VL-4B/tree/6b44a45873b4bbc7dca383922504430dc60eca23)

- 单图、batch 1、贪心解码，上下文上限为 256 token。
- 四核主干使用 W4BF16 语言层、BF16 视觉编码器及 LM head；单核像素解码器为 F16。
- `referring` 输出文字和归一化 xyxy 框，`matting` 另存浮点 alpha 和灰度 PNG。

例程使用 BSD-2-Clause。腾讯代码和权重使用 Apache-2.0，权重中的第三方组件遵循各自许可。[例程许可](LICENSE) · [上游许可](licenses/)

## 2. 运行环境准备

主机使用 Linux、Bash、Python 3 和 DFSS。板端实测为 CV84X6 SoC、Python 3.10.12、libsophon 0.4.16，系统内存 2.6 GiB，NPU 堆 24,320 MB。SDK 运行库、开发头文件和板端 Python 依赖见 [Python 例程](python/README.md#1-环境准备)。

从 sophon-demo 仓库根目录或本例发布源码包的解压根目录进入例程，以下宿主命令均在此目录执行。

```bash
cd sample/WeVisOne-VL-4B
python3 -m venv .venv-dfss && source .venv-dfss/bin/activate && python3 -m pip install dfss==1.11.1
```

## 3. 模型准备

### 3.1 使用提供的模型

在上述环境中预留至少 5 GB 可用空间。脚本从 DFSS 按整文件下载并校验，重复运行会复用校验通过的文件。

```bash
./scripts/download_bmodel.sh cv84x6_4b && sha256sum -c scripts/bmodels.sha256
```

下载前缀为 `open@sophgo.com:/sophon-demo/WeVisOne-VL-4B/`。两份 BModel 的远端文件名与下列树中一致；配套包 `wevisone-vl-4b-cv84x6-support-v0.1.1.tar.gz` 提供配置、提示词和示例图。[下载脚本](scripts/download_bmodel.sh) · [模型 SHA-256](scripts/bmodels.sha256)

```text
├── models/CV84X6/
│   ├── weights_w4bf16_seq256_bm1684x2_4core_static_20261204_144905.bmodel
│   └── wevisone_vl_4b_mask_f16_bm1684x2.bmodel
├── datasets/parasol.png
└── python/
    ├── config/           # 分词器、对话模板和模型配置
    ├── wevisone_vl/      # 腾讯提示词等配套代码
    └── inference.py
```

### 3.2 自行编译

在 x86 Linux 宿主用 TPU-MLIR 编译主干和像素解码器。工具链版本、原始权重下载、转换命令及支持的精度见[编译说明](docs/compilation.md)。

## 4. 例程测试

按 [Python 环境准备](python/README.md#1-环境准备) 部署后，在板端例程根目录运行。以下命令抠出图中下方中央的红伞，将坐标写入 `results/matting/result.json`，将第一个实例的透明度写入 `alpha-0.npy` 和 `alpha-0.png`。只需定位时将任务改为 `referring`，使用单独的输出目录。[参数及定位示例](python/README.md#2-单图推理)

```bash
.venv/bin/python python/inference.py --task matting --image datasets/parasol.png \
  --query 'the red umbrella in the lower center' --output results/matting
```

## 5. 精度测试

### 5.1 测试方法

在板端运行[两项测试](python/README.md#3-运行两项测试)。在宿主上用同一张 256 × 256 的 `datasets/parasol.png` 和描述 `the red umbrella in the lower center` [生成腾讯 FP32 参考](docs/evaluation.md#生成官方-fp32-参考)，再[比对板端输出](docs/evaluation.md#对比板端输出)。

### 5.2 测试结果

单图测试中，两端均检出一把红伞。`encoder_bmodel` 为视觉语言主干，抠图另用像素解码器；mask IoU 的前景阈值为 0.5。

| 测试平台 | 测试程序 | encoder_bmodel | decoder_bmodel | box IoU | mask IoU | alpha MAE |
| --- | --- | --- | --- | ---: | ---: | ---: |
| CV84X6 | inference.py --task referring | weights_w4bf16_seq256_bm1684x2_4core_static_20261204_144905.bmodel | — | 0.990559 | — | — |
| CV84X6 | inference.py --task matting | weights_w4bf16_seq256_bm1684x2_4core_static_20261204_144905.bmodel | wevisone_vl_4b_mask_f16_bm1684x2.bmodel | 0.990559 | 0.996010 | 0.001286 |

## 6. 性能测试

### 6.1 语言主干性能

在板端例程目录执行 `.venv/bin/python scripts/benchmark.py referring`。输入同上，batch 1，预热 1 次后取 3 次均值。首 token 延迟包含视觉编码和预填充，生成速度按后续 KV 解码步数计算。

| 测试平台 | 测试模型 | first token latency(s) | token per second(tokens/s) |
| --- | --- | ---: | ---: |
| CV84X6 | weights_w4bf16_seq256_bm1684x2_4core_static_20261204_144905.bmodel | 0.274 | 10.745 |

### 6.2 程序运行性能

抠图执行 `.venv/bin/python scripts/benchmark.py matting`。下表为相同输入和预热条件下每张图的平均耗时，单位为 ms。抠图的推理时间包含主干和像素解码器。[计时范围与复测方法](docs/evaluation.md#计时)

| 测试平台 | 测试程序 | 测试模型 | decode_time | preprocess_time | inference_time | postprocess_time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| CV84X6 | benchmark.py referring | weights_w4bf16_seq256_bm1684x2_4core_static_20261204_144905.bmodel | 4.97 | 7.04 | 1717.25 | 0.24 |
| CV84X6 | benchmark.py matting | weights_w4bf16_seq256_bm1684x2_4core_static_20261204_144905.bmodel<br>wevisone_vl_4b_mask_f16_bm1684x2.bmodel | 5.00 | 5.81 | 1755.17 | 153.63 |
