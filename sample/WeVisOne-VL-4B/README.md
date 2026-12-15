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

WeVisOne-VL-4B 可根据单张 RGB 图像和目标描述输出定位框，在抠图模式下还会为每个目标实例生成与原图同尺寸的 alpha 掩码。本例程在 CV84X6（BM1684X2）平台上基于 Python 与 libsophon BMRT 运行，源码与权重见[腾讯参考实现](https://github.com/Tencent/WeVisOne-VL/tree/80ecbdddb9526727c312f2c837d97e0ddf04e01f)与[原始权重](https://huggingface.co/tencent/WeVisOne-VL-4B/tree/6b44a45873b4bbc7dca383922504430dc60eca23)。

- 推理规格：单图输入、batch 1、贪心解码，上下文上限为 256 token。
- 模型精度：4 核主干采用 W4BF16 语言层、BF16 视觉编码器及 LM head；单核像素解码器采用 F16。
- 任务输出：`referring` 输出文本结果与归一化 xyxy 定位框；`matting` 在此基础上额外输出浮点 alpha 数组和灰度 PNG 掩码。

本例程采用 BSD-2-Clause 许可；腾讯参考实现与原始权重采用 Apache-2.0 许可，权重内的第三方组件遵循各自许可（详见[例程许可](LICENSE)与[上游许可](licenses/)）。

## 2. 运行环境准备

宿主机需具备 Linux、Bash、Python 3 和 DFSS 环境。板端实测环境为 CV84X6 SoC、Python 3.10.12、libsophon 0.4.16（系统内存 2.6 GiB，NPU 堆 24,320 MB）；SDK 运行库、开发头文件及板端 Python 依赖安装见 [Python 例程](python/README.md#1-环境准备)。

请从 sophon-demo 仓库根目录或本例发布源码包的解压根目录进入例程目录，后续宿主机命令均在此目录执行：

```bash
cd sample/WeVisOne-VL-4B
python3 -m venv .venv-dfss && source .venv-dfss/bin/activate && python3 -m pip install dfss==1.11.1
```

## 3. 模型准备

### 3.1 使用提供的模型

下载前请预留至少 5 GB 可用磁盘空间。脚本从 DFSS 按整文件下载并校验完整性，重复执行时会自动复用已校验通过的文件：

```bash
./scripts/download_bmodel.sh cv84x6_4b && sha256sum -c scripts/bmodels.sha256
```

上述资源位于 DFSS 路径 `open@sophgo.com:/sophon-demo/WeVisOne-VL-4B/` 下，两份 BModel 的远端文件名与下方目录树一致，配套包 `wevisone-vl-4b-cv84x6-support-v0.1.1.tar.gz` 提供模型配置、提示词与示例图（参见[下载脚本](scripts/download_bmodel.sh)与[模型 SHA-256](scripts/bmodels.sha256)）。下载后的目录结构如下：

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

在 x86 Linux 宿主机上用 TPU-MLIR 编译主干和像素解码器。工具链版本、原始权重获取、转换命令及支持的精度见[编译说明](docs/compilation.md)。

## 4. 例程测试

完成 [Python 环境准备](python/README.md#1-环境准备) 并在板端进入例程根目录后，即可执行单图推理。以下命令以图中下方中央的红伞为目标执行抠图，定位坐标写入 `results/matting/result.json`，第一个实例的透明度结果保存为 `alpha-0.npy` 和 `alpha-0.png`。若仅需目标定位，可将任务参数改为 `referring` 并指定独立输出目录，详见[参数及定位示例](python/README.md#2-单图推理)。

```bash
.venv/bin/python python/inference.py --task matting --image datasets/parasol.png \
  --query 'the red umbrella in the lower center' --output results/matting
```

## 5. 精度测试

### 5.1 测试方法

在板端按 batch 1 运行[两项测试](python/README.md#3-运行两项测试)，保存定位和抠图结果。在宿主机上用同一张 256 × 256 的 `datasets/parasol.png` 和同一段描述 `the red umbrella in the lower center` [生成腾讯 FP32 参考](docs/evaluation.md#生成官方-fp32-参考)，再取回结果并[比对板端输出](docs/evaluation.md#对比板端输出)。

### 5.2 测试结果

板端和 FP32 参考均检出一把红伞。下表为该单图的精度。`encoder_bmodel` 是视觉语言主干，抠图还需像素解码器 `decoder_bmodel`。计算 `mask IoU` 时取前景阈值 0.5，`alpha MAE` 衡量匹配实例的像素透明度平均绝对误差。

| 测试平台 | 测试程序 | encoder_bmodel | decoder_bmodel | box IoU | mask IoU | alpha MAE |
| --- | --- | --- | --- | ---: | ---: | ---: |
| CV84X6 | inference.py --task referring | weights_w4bf16_seq256_bm1684x2_4core_static_20261204_144905.bmodel | — | 0.990559 | — | — |
| CV84X6 | inference.py --task matting | weights_w4bf16_seq256_bm1684x2_4core_static_20261204_144905.bmodel | wevisone_vl_4b_mask_f16_bm1684x2.bmodel | 0.990559 | 0.996010 | 0.001286 |

## 6. 性能测试

### 6.1 语言主干性能

在板端例程根目录执行 `.venv/bin/python scripts/benchmark.py referring` 复测语言主干性能。测试采用与上节相同的单图输入及 batch 1 配置，加载模型后预热 1 次、连续计时 3 次并取算术平均值。其中，首 token 延迟（`first token latency`，单位 s）包含视觉编码与预填充耗时；生成速度（`token per second`，单位 tokens/s）按后续 KV 解码步数（含生成 EOS 的一步）除以该阶段耗时计算。

| 测试平台 | 测试模型 | first token latency(s) | token per second(tokens/s) |
| --- | --- | ---: | ---: |
| CV84X6 | weights_w4bf16_seq256_bm1684x2_4core_static_20261204_144905.bmodel | 0.274 | 10.745 |

### 6.2 程序运行性能

在板端例程根目录执行 `.venv/bin/python scripts/benchmark.py matting` 复测抠图。两项任务均使用上述单图，batch 1，预热 1 次后取 3 次均值，单位为 ms/图。计时从打开图像到返回结果数组。抠图的 `inference_time` 包含主干和像素解码器调用。详见[计时范围与复测方法](docs/evaluation.md#计时)。

| 测试平台 | 测试程序 | 测试模型 | decode_time | preprocess_time | inference_time | postprocess_time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| CV84X6 | benchmark.py referring | weights_w4bf16_seq256_bm1684x2_4core_static_20261204_144905.bmodel | 4.97 | 7.04 | 1717.25 | 0.24 |
| CV84X6 | benchmark.py matting | weights_w4bf16_seq256_bm1684x2_4core_static_20261204_144905.bmodel<br>wevisone_vl_4b_mask_f16_bm1684x2.bmodel | 5.00 | 5.81 | 1755.17 | 153.63 |
